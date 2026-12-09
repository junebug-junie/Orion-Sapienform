"""The Claude universe control plane: 127.0.0.1:8791, loopback only.

It spawns workers, types messages into their tmux panes, records handoffs and tangents,
raises flags for Prime every 15 s, and serves Prime's digest. Every write is a POST that
needs the X-DU-Token header and a JSON body with command_id, actor and authority_class.
A repeated command_id returns the first result and does nothing again.

Two tokens, both created at start with mode 600 in ~/.orion/dev-universe/:

- control.token: Juniper and her sessions. All authority classes.
- prime.token: the Prime seat. observe, propose and coordinate only; execute is refused.

Both live in the same user's home, so the split is a guard against mistakes, not a wall.

Nothing here merges, pushes or closes a PR. Design: docs/superpowers/specs/
2026-12-02-claude-prime-universe-design.md, section "Patch 2 + 3".

    python -m orion.dev_universe.control.server            # 127.0.0.1:8791
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from aiohttp import web

from orion.dev_universe import live as live_mod
from orion.dev_universe import resume as resume_mod
from orion.dev_universe.control import flags as flags_mod
from orion.dev_universe.control import handoff as handoff_mod
from orion.dev_universe.control import tangents as tangents_mod
from orion.dev_universe.control.log import AUTHORITY_CLASSES, EventLog, state_dir as default_state_dir, ts_of, valid_actor

PORT = 8791
CLASS_RANK = {c: i for i, c in enumerate(AUTHORITY_CLASSES)}
PRIME_CLASSES = frozenset({"observe", "propose", "coordinate"})
COMMAND_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,80}$")
FLAG_SECONDS = 15.0
PING_SECONDS = 60.0
# Edits older than this are not compared again; must be more than the same-file window.
EDIT_MEMORY_SECONDS = 180.0
# At start, events older than this raise no flag (a fresh install must not flood Prime).
FLAG_LOOKBACK_SECONDS = 600.0
MAX_MESSAGE_CHARS = 4000
MAIN_CHECKOUT = "/mnt/scripts/Orion-Sapienform"
PRIME_ROLE = (
    "You are Claude Prime, the one supervising seat of the Claude universe. Your role: observe, propose, "
    "coordinate. Never merge, push or close a PR. Act only through scripts/universe "
    "(python3 -m orion.dev_universe.control.cli): read `scripts/universe digest` when you start, at your own "
    "handoff, and when a line '[flag <kind>] run: scripts/universe digest' is typed to you. Talk to a worker "
    "with Claude Code's SendMessage when you want a conversation, and record what you sent with "
    "`scripts/universe log message`."
)
PRIME_FIRST_PROMPT = "Run scripts/universe digest and tell Juniper, in plain short sentences, what needs a manager."


# ----- tokens ---------------------------------------------------------------------------

def load_or_create_token(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    if path.exists():
        os.chmod(path, 0o600)
        tok = path.read_text().strip()
        if len(tok) >= 32:
            return tok
    tok = secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(tok + "\n")
    os.chmod(path, 0o600)
    return tok


# ----- launching and typing into tmux ---------------------------------------------------

def spawn_argv(name: str, folder: str, claude_args: list[str], env_extra: dict[str, str], *,
               conf: Path | None, scope: bool) -> list[str]:
    tmux = ["tmux", "-L", name]
    if conf is not None:
        tmux += ["-f", str(conf)]
    envs = [f"{k}={v}" for k, v in sorted(env_extra.items())]
    # Same layout as resume.launch_argv: an argv list, a login shell for PATH, exec so the
    # claude() wrapper function is skipped and no second tmux is nested.
    tmux += ["new-session", "-d", "-s", name, "-n", name, "-c", folder, "--",
             "bash", "-lic", 'exec "$@"', "_", "env", *envs, "claude", *claude_args]
    if scope:
        return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=orion-{name}", *tmux]
    return tmux


def launch_claude(claude_args: list[str], folder: str, env_extra: dict[str, str], *, name: str | None = None,
                  run=resume_mod._run, conf: Path | None = resume_mod.DEFAULT_CONF,
                  exists: Callable[[str], bool] | None = None, use_scope: bool | None = None) -> dict:
    """Start `claude <args>` in a new cc-* tmux server in its own systemd scope (resume.launch's
    pattern). Returns {"tmux", "scope"}. ValueError for bad input, RuntimeError when tmux did not come up."""
    if not folder or not os.path.isabs(folder) or not os.path.isdir(folder):
        raise ValueError(f"folder does not exist: {folder}")
    conf = conf if conf is not None and conf.is_file() else None
    exists = exists or (lambda n: run(["tmux", "-L", n, "has-session"]).returncode == 0)
    pick = (lambda: name) if name else (lambda: resume_mod.cc_name(folder))
    tmux_name = pick()
    for _ in range(5):
        if not exists(tmux_name):
            break
        if name:
            raise RuntimeError(f"tmux {name} already runs")
        tmux_name = pick()
    if not live_mod.TMUX_NAME_RE.match(tmux_name):
        raise ValueError(f"bad tmux name {tmux_name}")
    under_systemd = bool(os.environ.get("INVOCATION_ID"))
    scope = (under_systemd or shutil.which("systemd-run") is not None) if use_scope is None else use_scope
    proc = run(spawn_argv(tmux_name, folder, claude_args, env_extra, conf=conf, scope=scope))
    err = proc.stderr or proc.stdout or ""
    if (proc.returncode != 0 and scope and not under_systemd and not exists(tmux_name)
            and any(w in err for w in resume_mod._NO_USER_BUS)):
        scope = False
        proc = run(spawn_argv(tmux_name, folder, claude_args, env_extra, conf=conf, scope=False))
    if proc.returncode != 0 and not exists(tmux_name):
        raise RuntimeError(((proc.stderr or proc.stdout or "").strip() or f"tmux exit {proc.returncode}")[:300])
    if not exists(tmux_name):
        raise RuntimeError("tmux started but the session is gone (the command exited at once)")
    return {"tmux": tmux_name, "scope": scope}


def type_into(tmux: str, text: str, *, run=resume_mod._run) -> None:
    """Type one line into the pane, then Enter. Literal mode, so nothing in the text is a key name."""
    if not live_mod.TMUX_NAME_RE.match(tmux or ""):
        raise ValueError(f"bad tmux name {tmux!r}")
    one_line = " ".join(text.split())
    for argv in (["tmux", "-L", tmux, "send-keys", "-t", tmux, "-l", one_line],
                 ["tmux", "-L", tmux, "send-keys", "-t", tmux, "Enter"]):
        proc = run(argv)
        if proc.returncode != 0:
            raise RuntimeError(((proc.stderr or proc.stdout or "").strip() or "send-keys failed")[:300])


# ----- the control plane state and actions ----------------------------------------------

class Refused(Exception):
    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


class Control:
    """Everything the routes do, without HTTP. launch, type_text, live, snapshot and
    tmux_exists are injected so tests never start tmux or claude."""

    def __init__(self, state: Path | str | None = None, *, launch=launch_claude, type_text=type_into,
                 live: Callable[[], dict] = live_mod.live_sessions, snapshot: Callable[[], dict] | None = None,
                 tmux_exists: Callable[[str], bool] = live_mod.tmux_exists, clock: Callable[[], float] = time.time,
                 main_checkout: str = MAIN_CHECKOUT):
        self.state = default_state_dir(state)
        self.log = EventLog(self.state)
        self.launch, self.type_text, self.live_source = launch, type_text, live
        self.snapshot_source = snapshot or self._read_snapshot
        self.tmux_exists, self.clock, self.main_checkout = tmux_exists, clock, main_checkout
        self.lock = threading.Lock()
        self.flag_cursor = 0
        self.recent_edits: list[dict] = []
        self.raised: set[str] | None = None
        self.pending_ping: list[dict] = []
        self.last_ping = 0.0
        self.started = clock()

    # -- reads
    def _read_snapshot(self) -> dict:
        try:
            return json.loads((self.state / "snapshot.json").read_text())
        except (OSError, ValueError):
            return {}

    def live(self) -> dict:
        try:
            return self.live_source() or {}
        except Exception as exc:  # the live list is a convenience; never fatal
            return {"status": "unavailable", "error": str(exc)[:300], "sessions": []}

    def tangents(self) -> dict[str, dict]:
        return tangents_mod.reduce(self.log.all(contains="tangent_"))

    def spawn_bindings(self) -> dict[str, str]:
        return handoff_mod.spawn_bindings(self.log.all(contains="session_bound"))

    def handoffs(self) -> list[dict]:
        return [e for e in self.log.all(contains='"handoff"') if e.get("kind") == "handoff"]

    def handoff_from(self) -> dict[str, str]:
        """successor session id -> predecessor session id."""
        bound = self.spawn_bindings()
        out = {}
        for h in self.handoffs():
            sid = bound.get(h.get("spawn_id"))
            if sid and h.get("from_session"):
                out[sid] = h["from_session"]
        return out

    def prime(self) -> dict:
        try:
            seat = json.loads((self.state / "prime.json").read_text())
        except (OSError, ValueError):
            return {"running": False}
        if not isinstance(seat, dict):
            return {"running": False}
        seat["running"] = bool(seat.get("tmux")) and self.tmux_exists(seat["tmux"])
        if not seat.get("session_id") and seat.get("spawn_id"):
            seat["session_id"] = self.spawn_bindings().get(seat["spawn_id"])
        return seat

    def _write_prime(self, seat: dict) -> None:
        path = self.state / "prime.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(seat, fh, sort_keys=True)

    def pane_of(self, session_id: str) -> str | None:
        for s in self.live().get("sessions") or []:
            if s.get("session_id") == session_id and isinstance(s.get("open"), dict):
                return s["open"].get("tmux")
        seat = self.prime()
        if seat.get("running") and seat.get("session_id") == session_id:
            return seat["tmux"]
        return None

    def sessions_view(self) -> dict:
        snap = self.snapshot_source() or {}
        live = self.live()
        live_by = {s.get("session_id"): s for s in live.get("sessions") or [] if s.get("session_id")}
        frm = self.handoff_from()
        out = []
        seen = set()
        for s in snap.get("sessions") or []:
            sid = s.get("id")
            if not isinstance(sid, str):
                continue
            seen.add(sid)
            lv = live_by.get(sid)
            out.append({"session_id": sid, "title": s.get("display_title") or s.get("title"),
                        "workstream": s.get("workstream"), "cwd": s.get("cwd"), "prs": s.get("prs") or [],
                        "state": (lv.get("status") or "live") if lv else "ended",
                        "tmux": (lv.get("open") or {}).get("tmux") if lv else None, "handoff_from": frm.get(sid)})
        for sid, lv in live_by.items():
            if sid not in seen:
                out.append({"session_id": sid, "title": lv.get("name"), "workstream": None, "cwd": lv.get("cwd"),
                            "prs": [], "state": lv.get("status") or "live",
                            "tmux": (lv.get("open") or {}).get("tmux"), "handoff_from": frm.get(sid)})
        return {"live_status": live.get("status"), "sessions": out}

    def prime_cursor(self) -> int:
        cur = 0
        for e in self.log.all(contains="prime_read"):
            if e.get("kind") == "prime_read" and isinstance(e.get("cursor"), int):
                cur = e["cursor"]
        return cur

    def digest(self, since: int | None) -> dict:
        since = self.prime_cursor() if since is None else max(int(since), 0)
        new_events, cursor = self.log.read_since(since)
        view = self.sessions_view()
        live_sessions = [s for s in view["sessions"] if s["state"] != "ended"]
        return flags_mod.digest(since=since, cursor=cursor, new_events=new_events, tangents=self.tangents(),
                                sessions=live_sessions)

    # -- actions
    def _append(self, kind: str, actor: str, cls: str, command_id: str | None, **fields) -> dict:
        return self.log.append(kind, actor=actor, authority_class=cls, command_id=command_id,
                               at=self.clock(), **fields)

    def spawn(self, prompt: str, folder: str, *, actor: str, cls: str, command_id: str,
              from_node: str | None = None, seat: str | None = None, claude_extra: list[str] | None = None,
              name: str | None = None) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise Refused(400, "prompt is empty")
        if len(prompt) > handoff_mod.MAX_PAGE_CHARS:
            raise Refused(400, f"prompt is {len(prompt)} characters; the limit is {handoff_mod.MAX_PAGE_CHARS}")
        spawn_id = "sp-" + uuid.uuid4().hex[:12]
        env = {"ORION_DEV_UNIVERSE_SPAWN": spawn_id}
        if seat == "prime":
            env["ORION_DEV_UNIVERSE_SEAT"] = "prime"
        try:
            got = self.launch([*(claude_extra or []), prompt], folder, env, **({"name": name} if name else {}))
        except ValueError as exc:
            raise Refused(400, str(exc)) from None
        except RuntimeError as exc:
            raise Refused(502, f"tmux did not start: {exc}") from None
        self._append("spawned", actor, cls, command_id, spawn_id=spawn_id, folder=folder, tmux=got.get("tmux"),
                     from_node=from_node, seat=seat)
        return {"spawn_id": spawn_id, "tmux": got.get("tmux"), "scope": got.get("scope")}

    def deliver(self, session_id: str, text: str, *, actor: str, cls: str, command_id: str,
                kind: str = "message_delivered") -> dict:
        if not isinstance(text, str) or not text.strip():
            raise Refused(400, "text is empty")
        if len(text) > MAX_MESSAGE_CHARS:
            raise Refused(400, f"text is longer than {MAX_MESSAGE_CHARS} characters")
        tmux = self.pane_of(session_id)
        if not tmux:
            raise Refused(409, "that session is not in a cc-* tmux pane, so it cannot receive typed text")
        line = f"[from {actor}, command {command_id}] {text}"
        try:
            self.type_text(tmux, line)
        except (ValueError, RuntimeError) as exc:
            raise Refused(502, f"could not type into {tmux}: {exc}") from None
        self._append(kind, actor, cls, command_id, to_session=session_id, tmux=tmux, text=text[:500])
        return {"delivered": True, "tmux": tmux, "note": "delivered does not mean read"}

    def _budget_facts(self, session_id: str) -> dict:
        try:
            st = json.loads((self.state / "budget" / f"{session_id}.json").read_text())
            ev = st.get("last") or {}
            return {"budget_kind": ev.get("kind"), "prompts": ev.get("prompts"),
                    "context_share": ev.get("context_share")}
        except (OSError, ValueError, AttributeError):
            return {"budget_kind": None, "prompts": None, "context_share": None}

    def submit_handoff(self, page_path: str, *, actor: str, cls: str, command_id: str) -> dict:
        root = (self.state / "handoff").resolve()
        try:
            path = Path(page_path).expanduser().resolve()
        except (OSError, RuntimeError, TypeError):
            raise Refused(400, "page_path is not a path") from None
        if root not in path.parents or path.suffix != ".md":
            raise Refused(400, f"the page must be a .md file under {root}")
        try:
            text = path.read_text()
        except OSError as exc:
            raise Refused(400, f"cannot read the page: {exc}") from None
        tangents = self.tangents()
        open_ids = {t["id"] for t in tangents.values() if t["status"] == "open"}
        try:
            page = handoff_mod.validate(text, open_ids=open_ids)
        except handoff_mod.HandoffError as exc:
            raise Refused(400, f"page refused: {exc}") from None
        meta = page["meta"]
        from_session = str(meta["from_session"])
        seat = self.prime()
        prime_handoff = bool(seat.get("session_id")) and seat.get("session_id") == from_session
        if actor not in ("juniper", f"session:{from_session}") and not (actor == "prime" and prime_handoff):
            raise Refused(403, f"only the session itself ({from_session}) or juniper can submit its handoff")
        folder = self._folder_of(meta.get("worktree"))
        taken = set(tangents)
        plan: list[tuple[dict, str, list[str]]] = []  # (page line, its id, ids of its subs)
        for t in page["tangents"]:
            tid = t["id"] if t["op"] == "second" else tangents_mod.new_id(taken)
            taken.add(tid)
            subs = []
            for _ in t["subs"]:
                subs.append(tangents_mod.new_id(taken))
                taken.add(subs[-1])
            plan.append((t, tid, subs))
        new_ids = [tid for t, tid, _ in plan if t["op"] == "new"]
        text_out = handoff_mod.assign_ids(text, new_ids)
        if prime_handoff:
            got = self.spawn(text_out, folder, actor=actor, cls=cls, command_id=command_id, seat="prime",
                             claude_extra=["--append-system-prompt", PRIME_ROLE], name=self._prime_name())
            self._write_prime({"tmux": got["tmux"], "spawn_id": got["spawn_id"], "started_at": self.clock(),
                               "follows": from_session})
        else:
            got = self.spawn(text_out, folder, actor=actor, cls=cls, command_id=command_id)
        try:
            path.write_text(text_out)
        except OSError:
            pass
        lineage = str(meta["lineage"])
        parked, seconded = [], []
        for t, tid, subs in plan:
            if t["op"] == "new":
                self._append("tangent_parked", actor, cls, command_id, session_id=from_session, tangent_id=tid,
                             title=t["title"], parent=None, lineage=lineage, source=t["source"])
                parked.append(tid)
            else:
                self._append("tangent_seconded", actor, cls, command_id, session_id=from_session, tangent_id=tid,
                             lineage=lineage, source=t["source"])
                seconded.append(tid)
            for sub, sub_id in zip(t["subs"], subs):
                self._append("tangent_parked", actor, cls, command_id, session_id=from_session, tangent_id=sub_id,
                             title=sub["title"], parent=tid, lineage=lineage, source=sub["source"])
                parked.append(sub_id)
        self._append("handoff", actor, cls, command_id, session_id=from_session, from_session=from_session,
                     lineage=lineage, spawn_id=got["spawn_id"], page_path=str(path), worktree=folder,
                     prs=meta.get("prs") or [], parked=parked, seconded=seconded, prime=prime_handoff,
                     **self._budget_facts(from_session))
        return {"spawn_id": got["spawn_id"], "tmux": got["tmux"], "lineage": lineage, "parked": parked,
                "seconded": seconded, "page_path": str(path)}

    def _folder_of(self, worktree: Any) -> str:
        if not isinstance(worktree, str) or not worktree.strip():
            return self.main_checkout
        w = worktree.strip()
        if not os.path.isabs(w):
            w = os.path.normpath(os.path.join(self.main_checkout, w))
        if not os.path.isdir(w):
            raise Refused(400, f"worktree folder does not exist: {w}")
        return w

    def _prime_name(self) -> str:
        return f"cc-prime-{secrets.randbelow(0x10000):04x}"

    def prime_start(self, *, actor: str, cls: str, command_id: str) -> dict:
        seat = self.prime()
        if seat.get("running"):
            raise Refused(409, f"the Prime seat already runs in tmux {seat.get('tmux')}")
        got = self.spawn(PRIME_FIRST_PROMPT, self.main_checkout, actor=actor, cls=cls, command_id=command_id,
                         seat="prime", claude_extra=["--append-system-prompt", PRIME_ROLE], name=self._prime_name())
        self._write_prime({"tmux": got["tmux"], "spawn_id": got["spawn_id"], "started_at": self.clock()})
        self._append("prime_started", actor, cls, command_id, tmux=got["tmux"], spawn_id=got["spawn_id"])
        return got

    def resolve_tangent(self, tid: str, how: Any, ref: Any, *, actor: str, cls: str, command_id: str) -> dict:
        try:
            how, ref = tangents_mod.check_resolution(how, ref)
        except ValueError as exc:
            raise Refused(400, str(exc)) from None
        t = self.tangents().get(tid)
        if t is None:
            raise Refused(404, f"no tangent {tid}")
        if t["status"] != "open":
            raise Refused(409, f"{tid} is already resolved")
        self._append("tangent_resolved", actor, cls, command_id, tangent_id=tid, how=how, ref=ref)
        return {"tangent_id": tid, "how": how, "ref": ref}

    # -- flags
    def flag_tick(self) -> list[dict]:
        """Read new log lines, raise new flags, ping Prime at most once per PING_SECONDS."""
        now = self.clock()
        with self.lock:
            if self.raised is None:
                self.raised = flags_mod.raised_causes(self.log.all(contains='"flag"'))
            events, self.flag_cursor = self.log.read_since(self.flag_cursor)
            fresh = [e for e in events if (ts_of(e) or 0) >= self.started - FLAG_LOOKBACK_SECONDS]
            self.recent_edits = [e for e in self.recent_edits if (ts_of(e) or 0) >= now - EDIT_MEMORY_SECONDS]
            self.recent_edits += [e for e in fresh if e.get("kind") == "edit"]
            others = [e for e in fresh if e.get("kind") != "edit"]
            live = self.live()
            live_ids = ({s.get("session_id") for s in live.get("sessions") or []}
                        if live.get("status") == "ok" else None)
            found = flags_mod.new_flags(self.recent_edits + others, live_ids=live_ids, raised=self.raised)
            for f in found:
                self._append("flag", "hook", "observe", None, **f)
            self.pending_ping += found
            if self.pending_ping and now - self.last_ping >= PING_SECONDS:
                seat = self.prime()
                if seat.get("running"):
                    kind = self.pending_ping[-1]["flag"]
                    try:
                        self.type_text(seat["tmux"], f"[flag {kind}] run: scripts/universe digest")
                        self.last_ping = now
                        self.pending_ping = []
                        self._append("prime_pinged", "hook", "observe", None, flag=kind, tmux=seat["tmux"])
                    except (ValueError, RuntimeError) as exc:
                        print(f"prime ping failed: {exc}", flush=True)
            return found


# ----- HTTP -------------------------------------------------------------------------------

def make_app(control: Control, *, token: Callable[[], str], prime_token: Callable[[], str],
             flag_seconds: float | None = FLAG_SECONDS) -> web.Application:
    cmd_lock = asyncio.Lock()

    def who(request: web.Request) -> str | None:
        got = request.headers.get("X-DU-Token", "")
        if got and hmac.compare_digest(got.encode(), token().encode()):
            return "full"
        if got and hmac.compare_digest(got.encode(), prime_token().encode()):
            return "prime"
        return None

    async def command(request: web.Request, required: str | Callable[[dict], str],
                      fn: Callable[[dict, str, str, str], dict]) -> web.Response:
        holder = who(request)
        if holder is None:
            return web.json_response({"error": "missing or wrong X-DU-Token"}, status=401)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict):
            return web.json_response({"error": "the body must be a JSON object"}, status=400)
        cid, actor, cls = body.get("command_id"), body.get("actor"), body.get("authority_class")
        if not isinstance(cid, str) or not COMMAND_ID_RE.match(cid):
            return web.json_response({"error": "command_id is missing or malformed"}, status=400)
        if not valid_actor(actor):
            return web.json_response({"error": "actor must be juniper, prime, hook or session:<id>"}, status=400)
        if cls not in CLASS_RANK:
            return web.json_response({"error": f"authority_class must be one of {list(AUTHORITY_CLASSES)}"}, status=400)
        if holder == "prime":
            if cls not in PRIME_CLASSES:
                return web.json_response({"error": f"the Prime token is refused for {cls}"}, status=403)
            if actor != "prime":
                return web.json_response({"error": "the Prime token acts only as actor prime"}, status=403)
        need = required(body) if callable(required) else required
        if CLASS_RANK[cls] < CLASS_RANK[need]:
            return web.json_response({"error": f"this needs authority_class {need}, got {cls}"}, status=403)
        async with cmd_lock:
            prior = await asyncio.to_thread(control.log.find_command, cid)
            if prior is not None:
                return web.json_response({**(prior.get("result") or {}), "repeat": True},
                                         status=int(prior.get("status") or 200))
            try:
                result, status = await asyncio.to_thread(fn, body, actor, cls, cid), 200
            except Refused as exc:
                result, status = {"error": exc.reason}, exc.status
            await asyncio.to_thread(control.log.append, "command", actor=actor, authority_class=cls, command_id=cid,
                                    route=f"{request.method} {request.path}", status=status, result=result)
        return web.json_response(result, status=status)

    async def health(_):
        return web.json_response({"ok": True, "cursor": control.log.size()})

    async def get_sessions(_):
        return web.json_response(await asyncio.to_thread(control.sessions_view))

    async def post_sessions(request):
        def fn(body, actor, cls, cid):
            return control.spawn(body.get("prompt"), body.get("folder"), actor=actor, cls=cls, command_id=cid,
                                 from_node=body.get("from_node"))
        return await command(request, "execute", fn)

    async def post_message(request):
        sid = request.match_info["sid"]
        return await command(request, "coordinate", lambda b, a, c, i: control.deliver(
            sid, b.get("text"), actor=a, cls=c, command_id=i))

    async def post_ask_handoff(request):
        sid = request.match_info["sid"]
        return await command(request, "coordinate", lambda b, a, c, i: control.deliver(
            sid, handoff_mod.HANDOFF_INSTRUCTION, actor=a, cls=c, command_id=i, kind="handoff_asked"))

    async def post_handoffs(request):
        return await command(request, "coordinate", lambda b, a, c, i: control.submit_handoff(
            b.get("page_path"), actor=a, cls=c, command_id=i))

    async def get_tangents(request):
        state = await asyncio.to_thread(control.tangents)
        status = request.query.get("status")
        items = sorted((t for t in state.values() if status in (None, t["status"])),
                       key=lambda t: (t.get("parked_at") or "", t["id"]))
        return web.json_response({"tangents": items})

    async def post_resolve(request):
        tid = request.match_info["tid"]
        return await command(request, lambda b: "execute" if b.get("how") == "killed" else "coordinate",
                             lambda b, a, c, i: control.resolve_tangent(tid, b.get("how"), b.get("ref"),
                                                                        actor=a, cls=c, command_id=i))

    event_class = {"blocked": "propose", "scope_change": "propose", "message_sent": "coordinate",
                   "prime_read": "observe"}

    async def post_events(request):
        def fn(body, actor, cls, cid):
            kind = body.get("kind")
            sid = body.get("session_id") or (actor[len("session:"):] if actor.startswith("session:") else None)
            if kind == "blocked":
                reason = (body.get("reason") or "").strip() if isinstance(body.get("reason"), str) else ""
                if not reason:
                    raise Refused(400, "blocked needs a reason")
                return control._append("blocked", actor, cls, cid, session_id=sid, reason=reason[:1000])
            if kind == "scope_change":
                scope = (body.get("scope") or "").strip() if isinstance(body.get("scope"), str) else ""
                if not scope:
                    raise Refused(400, "scope_change needs a scope")
                return control._append("scope_change", actor, cls, cid, session_id=sid, scope=scope[:1000])
            if kind == "message_sent":
                to, text = body.get("to_session"), body.get("text")
                if not isinstance(to, str) or not to or not isinstance(text, str) or not text.strip():
                    raise Refused(400, "message_sent needs to_session and text")
                return control._append("message_sent", actor, cls, cid, session_id=sid, to_session=to,
                                       text=text[:MAX_MESSAGE_CHARS])
            if kind == "prime_read":
                cur = body.get("cursor")
                if not isinstance(cur, int) or isinstance(cur, bool) or cur < 0:
                    raise Refused(400, "prime_read needs an integer cursor")
                return control._append("prime_read", actor, cls, cid, cursor=cur)
            raise Refused(400, f"kind must be one of {sorted(event_class)}")
        return await command(request, lambda b: event_class.get(b.get("kind"), "execute"), fn)

    async def post_prime_start(request):
        return await command(request, "execute", lambda b, a, c, i: control.prime_start(actor=a, cls=c, command_id=i))

    async def get_prime(_):
        return web.json_response(await asyncio.to_thread(control.prime))

    def _since(request) -> int | None:
        raw = request.query.get("since")
        if raw is None or raw == "":
            return None
        if not raw.isdigit():
            raise web.HTTPBadRequest(text="since must be a byte cursor (an integer)")
        return int(raw)

    async def get_digest(request):
        return web.json_response(await asyncio.to_thread(control.digest, _since(request)))

    async def get_events(request):
        since = _since(request) or 0
        if "text/event-stream" not in request.headers.get("Accept", ""):
            events, cursor = await asyncio.to_thread(control.log.read_since, since)
            return web.json_response({"events": [e for e in events if e.get("kind") != "command"], "cursor": cursor})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(request)
        cursor = since
        try:
            while True:
                events, cursor = await asyncio.to_thread(control.log.read_since, cursor)
                for e in events:
                    if e.get("kind") != "command":
                        await resp.write(f"id: {cursor}\ndata: {json.dumps(e, sort_keys=True)}\n\n".encode())
                await resp.write(b": keepalive\n\n")
                await asyncio.sleep(2.0)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def flag_loop(app):
        async def loop():
            while True:
                try:
                    await asyncio.to_thread(control.flag_tick)
                except Exception as exc:  # one bad tick must not stop the loop
                    print(f"flag tick failed: {exc}", flush=True)
                await asyncio.sleep(flag_seconds)
        app["flag_task"] = asyncio.create_task(loop())

    async def stop_flag_loop(app):
        task = app.get("flag_task")
        if task:
            task.cancel()

    app = web.Application()
    if flag_seconds:
        app.on_startup.append(flag_loop)
        app.on_cleanup.append(stop_flag_loop)
    app.add_routes([
        web.get("/health", health),
        web.get("/sessions", get_sessions), web.post("/sessions", post_sessions),
        web.post("/sessions/{sid}/message", post_message), web.post("/sessions/{sid}/handoff", post_ask_handoff),
        web.post("/handoffs", post_handoffs),
        web.get("/tangents", get_tangents), web.post("/tangents/{tid}/resolve", post_resolve),
        web.post("/events", post_events), web.get("/events", get_events), web.get("/digest", get_digest),
        web.get("/prime", get_prime), web.post("/prime/start", post_prime_start),
    ])
    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claude universe control plane (loopback only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--state-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        print(f"refusing to serve on {args.host}: the control plane is loopback only", flush=True)
        return 2
    state = default_state_dir(args.state_dir)
    tok_path, prime_path = state / "control.token", state / "prime.token"
    load_or_create_token(tok_path)
    load_or_create_token(prime_path)
    control = Control(state)
    app = make_app(control, token=lambda: load_or_create_token(tok_path),
                   prime_token=lambda: load_or_create_token(prime_path))
    print(f"Claude universe control plane on http://{args.host}:{args.port}/ (tokens in {state})", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
