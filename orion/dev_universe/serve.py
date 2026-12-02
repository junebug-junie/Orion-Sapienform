"""Serve the Claude universe: the map, a fresh snapshot, live session state, and a
browser terminal into Claude sessions that run in tmux.

Run on the host (it reads ~/.claude and drives tmux, which no container can):

    python -m orion.dev_universe.serve --host 100.92.216.81 --port 8790 --allow-host athena

The map and snapshot are read-only. The terminal is a real shell into a Claude session,
so it needs a key: pair a browser once with /pair?key=<key> (the key is in
~/.orion/dev-universe/key). Deleting that file unpairs every browser and closes every
open terminal within seconds, without a restart. Every request must carry an allowed
Host header, and the terminal websocket an allowed Origin, so a page on another site
cannot reach it through DNS rebinding or a cross-site websocket.

Every terminal attach and detach is appended to ~/.orion/dev-universe/attach.jsonl
(time, tmux session, browser, address, how many other browsers were on it), because
whatever a browser types lands in the transcript as Juniper's turn.

Before it binds a non-loopback address, the server checks the tailnet: it refuses to
start when any peer belongs to another login or is shared in, or when it cannot tell
(--allow-foreign-peers overrides). The map is read-only but unauthenticated, and holds
Juniper's prompts and Claude Code's cost estimates.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from aiohttp import WSMsgType, web

from orion.dev_universe import live as live_mod
from orion.dev_universe import snapshot as snapshot_mod
from orion.dev_universe import terminal as terminal_mod

STATIC_DIR = Path(__file__).parent / "static"
STATIC_FILES = {
    "universe.html": "text/html",
    "universe.js": "text/javascript",
    "universe-core.js": "text/javascript",
    "terminal.js": "text/javascript",
    # Third-party code is vendored, never loaded from a CDN: these pages share an origin
    # with the terminal websocket, so any script on them could drive a Claude session.
    "vendor/three.module.min.js": "text/javascript",
    "vendor/OrbitControls.js": "text/javascript",
    "vendor/xterm.js": "text/javascript",
    "vendor/addon-fit.js": "text/javascript",
    "vendor/xterm.css": "text/css",
}
TERM_TOKEN_SECONDS = 600
COOKIE = "du_key"
# A forced rebuild runs gh and re-reads transcripts; one per this many seconds is plenty.
MIN_REFRESH_SECONDS = 15.0
LIVE_TTL_SECONDS = 3.0
# How often an open terminal checks that the pairing key has not been rotated.
KEY_WATCH_SECONDS = 2.0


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


class LiveCache:
    def __init__(self, source=live_mod.live_sessions, ttl: float = LIVE_TTL_SECONDS):
        self.source, self.ttl = source, ttl
        self.lock = threading.Lock()
        self.at = 0.0
        self.value: dict | None = None

    def get(self) -> dict:
        with self.lock:
            if self.value is None or time.time() - self.at >= self.ttl:
                self.value = self.source()
                self.at = time.time()
            return self.value


def load_or_create_key(state_dir: Path) -> str:
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    path = state_dir / "key"
    if path.exists():
        os.chmod(path, 0o600)
        key = path.read_text().strip()
        if len(key) >= 32:
            return key
    key = secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(key + "\n")
    os.chmod(path, 0o600)
    return key


class KeyFile:
    """The pairing key, read from the key file on every use.

    Deleting (or rewriting) ~/.orion/dev-universe/key rotates the key while the server
    runs: the next request makes a new key, every paired browser must pair again, and
    every open terminal closes within KEY_WATCH_SECONDS. No restart is needed.

    The file's contents are compared, not its inode, size and mtime: every key is 43
    characters, so an in-place rewrite with a preserved mtime would look unchanged.
    The file is one short line; reading it per request costs nothing."""

    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.lock = threading.Lock()

    def current(self) -> str:
        with self.lock:
            return load_or_create_key(self.state_dir)


def _hostname(value: str | None) -> str:
    if not value:
        return ""
    if "://" in value:
        value = urlparse(value).netloc
    if value.startswith("["):  # [ipv6]:port
        end = value.find("]")
        return value[1:end].lower() if end > 0 else ""
    return value.split(":", 1)[0].lower()


def term_token(key: str, name: str, now: float | None = None) -> str:
    exp = int((now or time.time()) + TERM_TOKEN_SECONDS)
    sig = hmac.new(key.encode(), f"{name}:{exp}".encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def check_term_token(key: str, name: str, token: str, now: float | None = None) -> bool:
    exp_s, _, sig = (token or "").partition(".")
    if not exp_s.isdigit() or int(exp_s) < (now or time.time()):
        return False
    want = hmac.new(key.encode(), f"{name}:{exp_s}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig.encode(), want.encode())


class AttachLog:
    """Appends one JSON line per terminal attach and detach to state_dir/attach.jsonl
    (mode 600) and prints it. Whatever a browser types lands in the Claude transcript
    as Juniper's own turn, so this is the record of which browser was attached when."""

    def __init__(self, state_dir: Path):
        self.path = state_dir / "attach.jsonl"
        self.lock = threading.Lock()

    def __call__(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, sort_keys=True)
        print(f"attach-log {line}", flush=True)
        with self.lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a") as fh:
                fh.write(line + "\n")


def _tailscale_status() -> dict:
    proc = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=10)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "tailscale status failed").strip()[:200])
    return json.loads(proc.stdout)


def tailnet_foreign_peers(status_source: Callable[[], dict] | None = None) -> tuple[str, list[str]]:
    """("ok", [host names of peers that belong to another login or are shared in]),
    or ("unknown", [reason]) when tailscale cannot be read. Unknown is not "none"."""
    try:
        st = (status_source or _tailscale_status)()
        me = st["Self"]["UserID"]
        peers = st.get("Peer") or {}
    except Exception as exc:  # no tailscale, bad JSON, missing Self: we cannot tell
        return "unknown", [str(exc)[:200]]
    foreign = sorted(str(p.get("HostName") or p.get("DNSName") or "?") for p in peers.values()
                     if p.get("UserID") != me or p.get("ShareeNode"))
    return "ok", foreign


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


TAILNET_NETS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))


def is_tailnet_address(host: str) -> bool:
    """A Tailscale address. 0.0.0.0, ::, a LAN address or a host name is not: binding one
    would serve the unpaired map to networks the tailnet check never looks at."""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(addr in net for net in TAILNET_NETS)


def make_app(*, snapshots: SnapshotCache, lives: LiveCache, key: str | Callable[[], str], allowed_hosts: set[str],
             allowed_origins: set[str], tmux_exists=live_mod.tmux_exists,
             bridge=terminal_mod.bridge, attach_log: Callable[[dict], None] | None = None) -> web.Application:
    """allowed_origins: exact scheme://host:port values. A page on another port of the same
    host is same-site to the browser and gets the cookie, so the port must match too.
    key: the pairing key, or a callable that returns the current one (KeyFile.current).
    attach_log: called with one dict per terminal attach and detach (AttachLog)."""
    key_of: Callable[[], str] = key if callable(key) else (lambda: key)
    allowed = {h.lower() for h in allowed_hosts}
    origins = {o.lower().rstrip("/") for o in allowed_origins}
    attached: dict[str, int] = {}  # tmux name -> browsers attached through this server

    def log_attach(event: dict) -> None:
        if attach_log is not None:
            try:
                attach_log(event)
            except Exception as exc:  # a full disk must not cut a working terminal
                print(f"attach-log write failed: {exc}", flush=True)

    def paired(request: web.Request, key: str | None = None) -> bool:
        got = request.cookies.get(COOKIE, "")
        return bool(got) and hmac.compare_digest(got.encode(), (key or key_of()).encode())

    @web.middleware
    async def host_guard(request: web.Request, handler):
        if _hostname(request.headers.get("Host")) not in allowed:
            return web.Response(status=403, text="host not allowed")
        return await handler(request)

    def static(name: str) -> web.Response:
        return web.Response(body=(STATIC_DIR / name).read_bytes(), content_type=STATIC_FILES[name],
                            charset="utf-8", headers={"Cache-Control": "no-store"})

    async def index(request):
        return static("universe.html")

    async def static_file(request):
        name = request.match_info["name"]
        if name not in STATIC_FILES:
            raise web.HTTPNotFound()
        return static(name)

    async def vendor_file(request):
        name = "vendor/" + request.match_info["name"]
        if name not in STATIC_FILES:
            raise web.HTTPNotFound()
        return static(name)

    async def favicon(request):
        return web.Response(status=204)

    async def snapshot_json(request):
        refresh = request.query.get("refresh") == "1"
        try:
            body = await asyncio.get_running_loop().run_in_executor(None, snapshots.get, refresh)
        except Exception as exc:  # report the failure, never serve a fake universe
            return web.json_response({"error": str(exc)[:500]}, status=500)
        return web.Response(body=body, content_type="application/json", headers={"Cache-Control": "no-store"})

    async def live_json(request):
        value = await asyncio.get_running_loop().run_in_executor(None, lives.get)
        return web.json_response({**value, "paired": paired(request)}, headers={"Cache-Control": "no-store"})

    async def pair(request):
        key = key_of()
        if not hmac.compare_digest(request.query.get("key", "").encode(), key.encode()):
            return web.Response(status=403, text="wrong or missing key")
        resp = web.HTTPFound("/")
        resp.set_cookie(COOKIE, key, max_age=365 * 86400, httponly=True, samesite="Strict", path="/")
        raise resp

    async def term_page(request):
        if not paired(request):
            return web.Response(status=403, text="This browser is not paired. Open the pairing link once.")
        name = request.query.get("s", "")
        if not live_mod.TMUX_NAME_RE.match(name):
            raise web.HTTPNotFound()
        # The websocket also needs this per-page token. Another origin cannot read this page,
        # so holding the cookie alone is not enough to open a session.
        html = (STATIC_DIR / "terminal.html").read_text().replace("{{TERM_TOKEN}}", term_token(key_of(), name))
        csp = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
               f"connect-src 'self' ws://{request.host}; img-src 'self' data:; frame-ancestors 'none'")
        return web.Response(text=html, content_type="text/html",
                            headers={"Cache-Control": "no-store", "Content-Security-Policy": csp})

    async def term_ws(request):
        key = key_of()  # the key this terminal is attached under; rotating it closes the terminal
        if not paired(request, key):
            return web.Response(status=403, text="not paired")
        if (request.headers.get("Origin") or "").lower().rstrip("/") not in origins:
            return web.Response(status=403, text="origin not allowed")
        name = request.query.get("s", "")
        if not check_term_token(key, name, request.query.get("t", "")):
            return web.Response(status=403, text="missing or expired page token; reload the page")
        if not live_mod.TMUX_NAME_RE.match(name) or not await asyncio.get_running_loop().run_in_executor(None, tmux_exists, name):
            return web.Response(status=404, text="no such Claude tmux session")
        try:
            rows, cols = int(request.query.get("rows", 40)), int(request.query.get("cols", 120))
        except ValueError:
            rows, cols = 40, 120
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=1 << 20)
        await ws.prepare(request)

        async def receive():
            async for msg in ws:
                if msg.type in (WSMsgType.TEXT, WSMsgType.BINARY):
                    yield msg.data
                else:
                    return

        async def send(data: bytes):
            if not ws.closed:
                await ws.send_bytes(data)

        async def watch_key():
            while not ws.closed:
                await asyncio.sleep(KEY_WATCH_SECONDS)
                try:
                    same = hmac.compare_digest(key_of().encode(), key.encode())
                except Exception:  # cannot read or rewrite the key: fail closed
                    same = False
                if not same:
                    cut["reason"] = "key_rotated"
                    await ws.close(code=4001, message=b"pairing key rotated")
                    return

        cut: dict[str, str | None] = {"reason": None}
        attach_id = secrets.token_hex(4)
        started = time.time()
        log_attach({"event": "attach", "at": started, "attach_id": attach_id, "tmux": name,
                    "remote": request.remote, "origin": request.headers.get("Origin"),
                    "user_agent": (request.headers.get("User-Agent") or "")[:200],
                    "others_attached": attached.get(name, 0)})
        attached[name] = attached.get(name, 0) + 1
        watcher = asyncio.create_task(watch_key())
        try:
            await bridge(name, send, receive, rows=rows, cols=cols)
        except asyncio.CancelledError:
            cut["reason"] = cut["reason"] or "server_stopped"
            raise
        except Exception:
            cut["reason"] = cut["reason"] or "bridge_error"
            raise
        finally:
            watcher.cancel()
            attached[name] -= 1
            if not attached[name]:
                del attached[name]
            if not ws.closed and not cut["reason"]:  # the tmux side ended first: the session exited or was detached
                cut["reason"] = "session_ended"
            ended = time.time()
            # Written before any await, so a second cancellation at shutdown cannot lose it.
            log_attach({"event": "detach", "at": ended, "attach_id": attach_id, "tmux": name,
                        "seconds": round(ended - started, 1), "reason": cut["reason"] or "browser_closed"})
            if not ws.closed:
                await ws.close(message=b"session detached")
        return ws

    app = web.Application(middlewares=[host_guard])
    app.add_routes([
        web.get("/", index), web.get("/index.html", index), web.get("/favicon.ico", favicon),
        web.get("/static/{name}", static_file), web.get("/static/vendor/{name}", vendor_file),
        web.get("/snapshot.json", snapshot_json),
        web.get("/live.json", live_json), web.get("/pair", pair),
        web.get("/term", term_page), web.get("/term/ws", term_ws),
    ])
    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve the Claude universe")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--ttl", type=float, default=120.0)
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--state-dir", type=Path, default=snapshot_mod.DEFAULT_STATE_DIR)
    ap.add_argument("--allow-host", action="append", default=[],
                    help="extra Host header name to accept, e.g. athena (repeatable)")
    ap.add_argument("--allow-foreign-peers", action="store_true",
                    help="start on a tailnet address even when a peer belongs to another login, or tailscale cannot be read")
    args = ap.parse_args(argv)
    if not is_loopback(args.host) and not is_tailnet_address(args.host) and not args.allow_foreign_peers:
        print(f"refusing to serve on {args.host}: not loopback and not a Tailscale address, so the tailnet "
              "check cannot cover who reaches it. Use the Tailscale IP or 127.0.0.1, or --allow-foreign-peers.",
              flush=True)
        return 2
    if not is_loopback(args.host):
        status, peers = tailnet_foreign_peers()
        if status != "ok" or peers:
            why = (f"tailnet peers of another login or shared in: {', '.join(peers)}" if status == "ok"
                   else f"cannot read the tailnet peer list ({peers[0]})")
            if not args.allow_foreign_peers:
                print(f"refusing to serve on {args.host}: {why}. The map holds Juniper's prompts and cost "
                      "estimates. Use --host 127.0.0.1, or --allow-foreign-peers.", flush=True)
                return 2
            print(f"WARNING serving on {args.host} with --allow-foreign-peers: {why}", flush=True)
        else:
            print("tailnet check ok: every peer belongs to this node's login", flush=True)
    keys = KeyFile(args.state_dir)
    keys.current()  # make the key file now, so the pairing hint below points at a real file
    hosts = {args.host, "127.0.0.1", "localhost", *args.allow_host}
    app = make_app(snapshots=SnapshotCache(args.state_dir, args.ttl, args.days), lives=LiveCache(), key=keys.current,
                   allowed_hosts=hosts, allowed_origins={f"http://{h}:{args.port}" for h in hosts},
                   attach_log=AttachLog(args.state_dir))
    print(f"Claude universe on http://{args.host}:{args.port}/  (pair a browser once: "
          f"http://{args.host}:{args.port}/pair?key=<contents of {args.state_dir / 'key'}>)", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
