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

It also proxies three reads of the control plane (127.0.0.1:8791): GET /control/tangents,
/control/digest and /control/events. They need the pairing cookie, like /term, because the
digest and events carry blocked reasons and logged message text; unpaired gets 401 JSON.
Only GETs: no route here forwards a POST to the control plane, so nothing reached through
the map can spawn, type into a session, or resolve a tangent. A down control plane answers
503 with a reason.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import getpass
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

import aiohttp
from aiohttp import WSMsgType, web

from orion.dev_universe import live as live_mod
from orion.dev_universe import on_screen as on_screen_mod
from orion.dev_universe import resume as resume_mod
from orion.dev_universe import sessions_table
from orion.dev_universe import snapshot as snapshot_mod
from orion.dev_universe import terminal as terminal_mod
from orion.dev_universe import touched as touched_mod

STATIC_DIR = Path(__file__).parent / "static"
STATIC_FILES = {
    "universe.html": "text/html",
    "universe.js": "text/javascript",
    "universe-core.js": "text/javascript",
    "terminal.js": "text/javascript",
    "sessions.js": "text/javascript",
    "sessions-core.js": "text/javascript",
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
KEY_WATCH_SECONDS = 1.0
# How often the freshness watcher looks for a new or ended session (a poke file, or a
# transcript folder whose mtime moved), and the least time between two rebuilds it starts.
WATCH_SECONDS = 2.0
WATCH_MIN_REBUILD_SECONDS = 4.0
# Scanning every cc-* tmux server takes about a second on athena, so the on-screen
# save does not run on every freshness tick.
ON_SCREEN_SAVE_SECONDS = 15.0
WATCH_TASK = web.AppKey("watch_task", asyncio.Task)
# The control plane (orion/dev_universe/control/server.py), loopback only. The map proxies
# three of its reads and nothing else: no POST ever goes through this server.
CONTROL_URL = "http://127.0.0.1:8791"
CONTROL_TIMEOUT_SECONDS = 5.0
# map path -> (control plane path, query keys passed on). GET /digest on the control plane
# never moves Prime's cursor (only a POST /events prime_read does), so no flag is needed.
# Every one needs the pairing cookie (control_read answers 401 without it).
CONTROL_READS = {
    "/control/tangents": ("/tangents", ("status",)),
    "/control/digest": ("/digest", ("since",)),
    "/control/events": ("/events", ("since",)),
}
RESUME_TOKEN_NAME = "@resume"  # never a tmux name (those start with cc-), so the two tokens cannot be swapped


class SnapshotCache:
    def __init__(self, state_dir: Path, ttl: float, window_days: float, builder=snapshot_mod.run):
        self.state_dir, self.ttl, self.window_days, self.builder = state_dir, ttl, window_days, builder
        self.lock = threading.Lock()
        self._bg_lock = threading.Lock()
        self._bg_running = False
        self._bg_failed_at = 0.0

        self._parsed: tuple[tuple[int, int, int], dict] | None = None

    def _age(self) -> float | None:
        try:
            return time.time() - (self.state_dir / "snapshot.json").stat().st_mtime
        except OSError:
            return None

    def _stamp(self, st: os.stat_result) -> tuple[int, int, int]:
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def _read(self) -> tuple[bytes, tuple[int, int, int]]:
        path = self.state_dir / "snapshot.json"
        # snapshot.run replaces the file in one step. Stat, read, stat again, so the
        # bytes and the stamp belong to the same file. A replace in between retries.
        for _ in range(5):
            before = self._stamp(path.stat())
            body = path.read_bytes()
            after = path.stat()
            stamp = self._stamp(after)
            if before == stamp and len(body) == after.st_size:
                return body, stamp
        raise OSError(f"{path} changed while it was being read")

    def _rebuild_in_background(self) -> None:
        if time.time() - self._bg_failed_at < MIN_REFRESH_SECONDS:
            return
        with self._bg_lock:
            if self._bg_running or self.lock.locked():
                return
            self._bg_running = True

        def run() -> None:
            try:
                with self.lock:
                    age = self._age()
                    if age is None or age >= self.ttl:
                        self.builder(state_dir=self.state_dir, window_days=self.window_days)
            except Exception as exc:  # a failed rebuild leaves the last snapshot in place
                self._bg_failed_at = time.time()
                print(f"snapshot rebuild failed: {exc}", flush=True)
            finally:
                with self._bg_lock:
                    self._bg_running = False

        threading.Thread(target=run, daemon=True, name="snapshot-rebuild").start()

    def _get(self, refresh: bool, min_age: float | None) -> tuple[bytes, tuple[int, int, int]]:
        age = self._age()
        floor = MIN_REFRESH_SECONDS if min_age is None else min_age
        forced = refresh and (age is None or age >= floor)
        # A rebuild on this host now takes about a minute. Hub waits 8 seconds.
        # Readers keep the last snapshot; only a missing file, or an asked refresh, waits.
        if age is not None and not forced:
            if age >= self.ttl:
                self._rebuild_in_background()
            return self._read()
        with self.lock:
            age = self._age()
            stale = age is None or age >= self.ttl
            forced = refresh and (age is None or age >= floor)
            if stale or forced:
                self.builder(state_dir=self.state_dir, window_days=self.window_days)
            return self._read()

    def get(self, refresh: bool = False, min_age: float | None = None) -> bytes:
        """The snapshot bytes. A reader gets the last file at once. A missing file is
        built first. refresh rebuilds when the file is older than min_age
        (MIN_REFRESH_SECONDS unless given). An old file is rebuilt in the background."""
        return self._get(refresh, min_age)[0]

    def parsed(self) -> dict:
        """The snapshot as a dict, parsed once per build."""
        body, stamp = self._get(False, None)
        cached = self._parsed
        if cached is None or cached[0] != stamp:
            cached = (stamp, json.loads(body))
            self._parsed = cached
        return cached[1]

    def built_at(self) -> float | None:
        try:
            return (self.state_dir / "snapshot.json").stat().st_mtime
        except OSError:
            return None


class FreshnessWatch:
    """Notices a new or ended session without waiting for the snapshot TTL.

    Two cheap signals, both file mtimes: the poke file that the Claude Code SessionStart
    and SessionEnd hooks touch (scripts/hooks/dev_universe_poke.py), and the transcript
    folders (a new transcript file or chat folder moves its folder's mtime; Cursor has no
    hooks, so this is how Cursor chats show up). When the signature changes, the server
    rebuilds the snapshot. GitHub titles come from a cache. On 2027-01-01 a rebuild
    on athena took 59 seconds."""

    def __init__(self, poke: Path, folders: Callable[[], list[Path]]):
        self.poke, self.folders = poke, folders
        self.last: tuple | None = None

    def signature(self) -> tuple:
        out = []
        for p in [self.poke, *self.folders()]:
            try:
                out.append((str(p), p.stat().st_mtime_ns))
            except OSError:
                out.append((str(p), None))
        return tuple(out)

    def changed(self) -> bool:
        sig = self.signature()
        if self.last is None:
            self.last = sig
            return False
        moved = sig != self.last
        self.last = sig
        return moved


def read_linger(run=subprocess.run, user: str | None = None) -> bool | None:
    """True or False from loginctl; None when it cannot be read."""
    try:
        out = run(["loginctl", "show-user", user or getpass.getuser(), "-p", "Linger", "--value"],
                  capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    v = (out.stdout or "").strip().lower()
    return True if v == "yes" else False if v == "no" else None


def watch_folders(projects_root: Path, cursor_root: Path, project_glob: str) -> Callable[[], list[Path]]:
    """projects_root: ~/.claude/projects. cursor_root: ~/.cursor/projects."""
    def folders() -> list[Path]:
        out = [projects_root, cursor_root]  # the roots: a new project folder moves their mtime
        out += [p for p in projects_root.glob(project_glob) if p.is_dir()] if projects_root.is_dir() else []
        out += [p / "agent-transcripts" for p in cursor_root.glob(project_glob)] if cursor_root.is_dir() else []
        return out
    return folders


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

    def invalidate(self) -> None:
        with self.lock:
            self.at = 0.0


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
             bridge=terminal_mod.bridge, attach_log: Callable[[dict], None] | None = None,
             resumed: Callable[[], dict] = live_mod.tmux_resumed, launcher=resume_mod.launch,
             folder_exists: Callable[[str], bool] = os.path.isdir,
             watch: FreshnessWatch | None = None, linger: bool | None = None,
             control_url: str | None = CONTROL_URL,
             save_on_screen: Callable[[], Any] | None = None) -> web.Application:
    """allowed_origins: exact scheme://host:port values. A page on another port of the same
    host is same-site to the browser and gets the cookie, so the port must match too.
    key: the pairing key, or a callable that returns the current one (KeyFile.current).
    attach_log: called with one dict per terminal attach and detach, and per resume launch (AttachLog).
    resumed: session id -> cc-* tmux pane started with --resume (live.tmux_resumed).
    launcher: starts a resume in a new cc-* tmux server (resume.launch).
    watch: rebuilds the snapshot soon after a session starts or ends (FreshnessWatch).
    linger: the user's systemd linger setting, read once at start (read_linger); False puts a
    "stops at logout" note on every Resume row.
    control_url: the control plane; its GET /tangents, /digest and /events are proxied under
    /control/. None turns the proxy off (503)."""
    key_of: Callable[[], str] = key if callable(key) else (lambda: key)
    allowed = {h.lower() for h in allowed_hosts}
    origins = {o.lower().rstrip("/") for o in allowed_origins}
    attached: dict[str, int] = {}  # tmux name -> browsers attached through this server
    # /sessions.json asks every cc-* socket. Cache that scan the same way live panes are cached.
    resumed_cache = LiveCache(source=resumed, ttl=LIVE_TTL_SECONDS)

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
        # snapshot_built_at lets an open page reload the snapshot as soon as the watcher rebuilt it.
        return web.json_response({**value, "paired": paired(request), "snapshot_built_at": snapshots.built_at()},
                                 headers={"Cache-Control": "no-store"})

    def _sessions(q: str, source: str, live_filter: str, limit: int, is_paired: bool, headless: str = "") -> dict:
        return sessions_table.sessions_payload(
            snapshots.parsed(), lives.get(), resumed_cache.get(), q=q, source=source, live_filter=live_filter,
            headless=headless, linger=linger,
            limit=limit, paired=is_paired, folder_exists=folder_exists,
            history=touched_mod.HISTORY, state_dir=snapshots.state_dir)

    async def sessions_json(request):
        try:
            limit = int(request.query.get("limit", sessions_table.DEFAULT_LIMIT))
        except ValueError:
            limit = sessions_table.DEFAULT_LIMIT
        try:
            body = await asyncio.get_running_loop().run_in_executor(
                None, _sessions, request.query.get("q", ""), request.query.get("source", ""),
                request.query.get("live", ""), limit, paired(request), request.query.get("headless", ""))
        except Exception as exc:  # report the failure, never serve a fake table
            return web.json_response({"error": str(exc)[:500]}, status=500)
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    async def sessions_page(request):
        # Framing is refused: the page has Resume buttons, and a framing page could trick a click.
        csp = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
               "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        return web.Response(body=(STATIC_DIR / "sessions.html").read_bytes(), content_type="text/html", charset="utf-8",
                            headers={"Cache-Control": "no-store", "Content-Security-Policy": csp})

    async def resume_token(request):
        # Fetched by the sessions page itself. Another origin cannot read this response (no
        # CORS), so holding the cookie alone is not enough to start a session.
        if not paired(request):
            return web.json_response({"error": "not paired"}, status=403)
        return web.json_response({"token": term_token(key_of(), RESUME_TOKEN_NAME)}, headers={"Cache-Control": "no-store"})

    launching: set[str] = set()

    async def resume(request):
        key = key_of()
        if not paired(request, key):
            return web.json_response({"error": "This browser is not paired. Open the pairing link once."}, status=403)
        origin = (request.headers.get("Origin") or "").lower().rstrip("/")
        if origin not in origins:
            return web.json_response({"error": "origin not allowed"}, status=403)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return web.json_response({"error": "expected JSON"}, status=400)
        if not isinstance(body, dict) or not check_term_token(key, RESUME_TOKEN_NAME, str(body.get("token") or "")):
            return web.json_response({"error": "missing or expired page token; reload the page"}, status=403)
        sid = str(body.get("session_id") or "")
        if not sessions_table.SESSION_ID_RE.match(sid):
            return web.json_response({"error": "not a session id"}, status=400)
        if sid in launching:
            return web.json_response({"error": "This session is already starting."}, status=409)
        launching.add(sid)
        loop = asyncio.get_running_loop()
        try:
            def plan():
                snap = snapshots.parsed()
                one = {**snap, "sessions": [s for s in snap.get("sessions") or [] if s.get("id") == sid]}
                # Fresh live state, not the 3-second cache: a double launch is worse than a slow click.
                rows = sessions_table.build_rows(one, lives.source(), resumed(), folder_exists=folder_exists)
                return rows[0] if rows else None
            row = await loop.run_in_executor(None, plan)
            if row is None:
                return web.json_response({"error": "No such session in the map's window."}, status=404)
            if not row["resume"]["available"]:
                log_attach({"event": "resume_refused", "at": time.time(), "session_id": sid, "source": row["source"],
                            "headless": row.get("headless"), "why": row["resume"]["why_not"], "remote": request.remote,
                            "origin": request.headers.get("Origin"),
                            "user_agent": (request.headers.get("User-Agent") or "")[:200]})
                return web.json_response({"error": row["resume"]["why_not"], "live": row["live"],
                                          "shell": row["resume"]["shell"]}, status=409)
            try:
                out = await loop.run_in_executor(None, lambda: launcher(row["source"], sid, row["folder"]))
            except (ValueError, RuntimeError, OSError) as exc:
                log_attach({"event": "resume_failed", "at": time.time(), "session_id": sid, "source": row["source"],
                            "folder": row["folder"], "error": str(exc)[:300], "remote": request.remote,
                            "origin": request.headers.get("Origin"),
                            "user_agent": (request.headers.get("User-Agent") or "")[:200]})
                return web.json_response({"error": f"Could not start it: {exc}"}, status=500)
            log_attach({"event": "resume_launch", "at": time.time(), "session_id": sid, "source": row["source"],
                        "folder": row["folder"], "tmux": out["tmux"], "scope": out.get("scope"),
                        "remote": request.remote, "origin": request.headers.get("Origin"),
                        "user_agent": (request.headers.get("User-Agent") or "")[:200]})
            lives.invalidate()  # the next live read shows it running
            resumed_cache.invalidate()  # the next table read asks tmux again
            return web.json_response({"tmux": out["tmux"], "term": "/term?s=" + out["tmux"]})
        finally:
            launching.discard(sid)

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

    async def control_read(request):
        """A read-only GET of the control plane, for a paired browser only. JSON only: /events
        is asked without SSE."""
        if not paired(request):
            return web.json_response({"error": "this browser is not paired; open the pairing link once"},
                                     status=401, headers={"Cache-Control": "no-store"})
        upstream_path, keys = CONTROL_READS[request.path]
        if not control_url:
            return web.json_response({"error": "control plane proxy is off", "reason": "no control URL"}, status=503)
        params = {k: request.query[k] for k in keys if k in request.query}
        url = control_url.rstrip("/") + upstream_path
        try:
            timeout = aiohttp.ClientTimeout(total=CONTROL_TIMEOUT_SECONDS)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, params=params, headers={"Accept": "application/json"}) as resp:
                    text = await resp.text()
                    status = resp.status
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            return web.json_response({"error": f"the control plane is not answering at {control_url}",
                                      "reason": (str(exc) or type(exc).__name__)[:300]}, status=503,
                                     headers={"Cache-Control": "no-store"})
        try:
            body = json.loads(text)
        except ValueError:
            return web.json_response({"error": "the control plane answered with something that is not JSON",
                                      "status": status, "reason": text[:300]}, status=502)
        return web.json_response(body, status=status, headers={"Cache-Control": "no-store"})

    async def watch_loop(app_):
        loop = asyncio.get_running_loop()
        last_build = 0.0
        last_on_screen = 0.0
        pending = False
        while True:
            await asyncio.sleep(WATCH_SECONDS)
            try:
                pending = await loop.run_in_executor(None, watch.changed) or pending
                if time.time() - last_on_screen >= ON_SCREEN_SAVE_SECONDS:
                    last_on_screen = time.time()
                    saver = save_on_screen or (lambda: on_screen_mod.tick(snapshots.state_dir))
                    try:
                        await loop.run_in_executor(None, saver)
                    except Exception as exc:
                        print(f"on-screen save failed: {exc}", flush=True)
                if pending and time.time() - last_build >= WATCH_MIN_REBUILD_SECONDS:
                    last_build = time.time()
                    await loop.run_in_executor(None, lambda: snapshots.get(refresh=True, min_age=0.0))
                    pending = False  # only after a good build: a failed one is tried again next tick
                    lives.invalidate()
                    resumed_cache.invalidate()
                    print(f"freshness rebuild: a session started or ended; snapshot rebuilt in "
                          f"{time.time() - last_build:.1f} s", flush=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a failed rebuild is retried at the next change, never fatal
                print(f"freshness rebuild failed: {exc}", flush=True)

    async def start_watch(app_):
        app_[WATCH_TASK] = asyncio.create_task(watch_loop(app_))

    async def stop_watch(app_):
        app_[WATCH_TASK].cancel()
        try:
            await app_[WATCH_TASK]
        except asyncio.CancelledError:
            pass

    app = web.Application(middlewares=[host_guard])
    if watch is not None:
        app.on_startup.append(start_watch)
        app.on_cleanup.append(stop_watch)
    app.add_routes([
        web.get("/", index), web.get("/index.html", index), web.get("/favicon.ico", favicon),
        web.get("/static/{name}", static_file), web.get("/static/vendor/{name}", vendor_file),
        web.get("/snapshot.json", snapshot_json),
        web.get("/live.json", live_json), web.get("/pair", pair),
        web.get("/term", term_page), web.get("/term/ws", term_ws),
        web.get("/sessions", sessions_page), web.get("/sessions.json", sessions_json),
        web.get("/sessions/token", resume_token), web.post("/resume", resume),
        *[web.get(path, control_read) for path in CONTROL_READS],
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
    ap.add_argument("--control-url", default=CONTROL_URL,
                    help="the control plane whose GET /tangents, /digest and /events the map proxies")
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
    # GitHub titles are reused for one TTL. On 2026-12-31 a rebuild on athena still took about a minute.
    builder = functools.partial(snapshot_mod.run, github_max_age=args.ttl)
    watch = FreshnessWatch(args.state_dir / "poke", watch_folders(snapshot_mod.DEFAULT_PROJECTS_ROOT,
                                                                  snapshot_mod.DEFAULT_CURSOR_ROOT,
                                                                  snapshot_mod.DEFAULT_PROJECT_GLOB))
    app = make_app(snapshots=SnapshotCache(args.state_dir, args.ttl, args.days, builder=builder), lives=LiveCache(),
                   key=keys.current, allowed_hosts=hosts, allowed_origins={f"http://{h}:{args.port}" for h in hosts},
                   attach_log=AttachLog(args.state_dir), watch=watch, linger=read_linger(),
                   control_url=args.control_url)
    print(f"Claude universe on http://{args.host}:{args.port}/  (pair a browser once: "
          f"http://{args.host}:{args.port}/pair?key=<contents of {args.state_dir / 'key'}>)", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
