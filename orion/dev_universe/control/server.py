"""The Claude universe control plane: 127.0.0.1:8791, loopback only.

It spawns workers, types messages into their tmux panes, records handoffs and tangents,
raises flags for Prime every 15 s, and serves Prime's digest. Every write is a POST that
needs the X-DU-Token header and a JSON body with command_id, actor and authority_class.
A repeated command_id returns the first successful result and does nothing again.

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
import shlex
import shutil
import subprocess
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Callable

from aiohttp import web

from orion.dev_universe import live as live_mod
from orion.dev_universe import resume as resume_mod
from orion.dev_universe.control import find as find_mod
from orion.dev_universe.control import flags as flags_mod
from orion.dev_universe.control import handoff as handoff_mod
from orion.dev_universe.control import tangents as tangents_mod
from orion.dev_universe.control.fold import LogFold
from orion.dev_universe.control.log import (AUTHORITY_CLASSES, SESSION_ID_RE, EditLog, EditTail, EventLog,
                                            state_dir as default_state_dir, ts_of, valid_actor)

PORT = 8791
CLASS_RANK = {c: i for i, c in enumerate(AUTHORITY_CLASSES)}
PRIME_CLASSES = frozenset({"observe", "propose", "coordinate"})
COMMAND_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,80}$")
FLAG_SECONDS = 15.0
PING_SECONDS = 60.0
# The flagger keeps only edits younger than this in memory (10 minutes); must be more than
# the same-file window.
EDIT_MEMORY_SECONDS = 600.0
# At start, events older than this raise no flag (a fresh install must not flood Prime).
FLAG_LOOKBACK_SECONDS = 600.0
# A spawn with no session_bound after this long is flagged spawn_unbound: claude is up but never
# ran a turn (for example it waits at "Do you trust the files in this folder?").
UNBOUND_SECONDS = 60.0
# Spawns logged up to this long before the control plane started are still checked once.
UNBOUND_LOOKBACK_SECONDS = 600.0
MAX_MESSAGE_CHARS = 4000
# The same words from the same sender to the same session within this time are sent once.
REPEAT_SECONDS = 600.0
# Link rows that count as a touch: about 0.104 of all, and never above 0.257 of any newest 100 (2026-12-24).
MAX_TOUCH_SHARE, LINKS_JUDGED = 0.4, 100
# Hours from the newest link row to the newest work. In three weeks 0 to 2, but for 2 hours after a long break.
HOURS_WITHOUT_LINKS = 4
# States in which typed text goes to the input box. "waiting" means a dialog is open.
TYPE_OK = frozenset({"idle", "busy", "shell"})
# Flags that never wake Prime. A parked tangent waits in the digest: it was 421 of the first 487 flags, and
# each wake is a full model turn.
NO_PING_FLAGS = frozenset({"tangent_parked"})
# tmux refuses a command line much over ~16 KB. A spawn's prompt, extra args and folder must
# fit under this, encoded as UTF-8. A handoff prompt is short: it points at the page on disk.
MAX_SPAWN_ARG_BYTES = 12_000
# After a launch, wait this long and check the pane again. claude that exits at once (a bad
# argument, a crash) leaves no session, and the caller must hear about it.
SETTLE_SECONDS = 2.0
MAIN_CHECKOUT = "/mnt/scripts/Orion-Sapienform"
PRIME_ROLE = (
    "You are Claude Prime, the one supervising seat of the Claude universe. (You are not Orion's Prime slow loop.) Your role: observe, propose, "
    "coordinate. Never merge, push or close a PR. Act only through scripts/universe "
    "(python3 -m orion.dev_universe.control.cli): read `scripts/universe digest` when you start, at your own "
    "handoff, and when a line '[flag <kind>] run: scripts/universe digest' is typed to you. "
    "Juniper tells you news for a session, such as 'PR 5769 merged, awaiting deploy'. Pass it on with "
    "`scripts/universe tell \"<PR number or words>\" 'Juniper says: \"<her exact words>\"'`. It finds the one "
    "session that owns the work now and types to that session only. When it names several sessions or none, "
    "show her those lines and ask which one; never tell them all, and do not use ListAgents to search. "
    "Add nothing to her words: a deploy she did not ask for is not approved by news of a merge. You may pass on her "
    "yes to a deploy only as her exact words, and only when they name the service; if they do not, ask her which "
    "service first. Then tell her "
    "in one line which session got it. When a session answers you, its line starts '[from session:<id>'. "
    "For a longer conversation use Claude Code's SendMessage and record it with `scripts/universe log message`."
)
PRIME_FIRST_PROMPT = "Run scripts/universe digest and tell Juniper, in plain short sentences, what needs a manager."


def handoff_prompt(lineage: str, page: Path | str) -> str:
    """The successor's first prompt. Short, so it never hits tmux's command limit; the page stays on disk."""
    return (f"You are continuing lineage {lineage} after a handoff. Read your handoff page first: {page}. "
            "Then continue from its Doing and Open sections.")


def from_line(actor: str, command_id: str, text: str) -> str:
    """The line typed into a pane for a delivered message."""
    return f"[from {actor}, command {command_id}] {text}"


def ping_line(kind: str) -> str:
    """The line typed into Prime's pane for a flag."""
    return f"[flag {kind}] run: scripts/universe digest"


USER_SETTINGS = Path.home() / ".claude" / "settings.json"


def _mentions_poke(settings: Path) -> bool:
    try:
        return b"dev_universe_poke.py" in settings.read_bytes()
    except OSError:
        return False


def can_bind(folder: str) -> bool:
    """True when the checkout claude starts in has a SessionStart hook that logs session_bound,
    registered in that checkout's .claude/settings.json or settings.local.json, or in ~/.claude/settings.json
    (Claude Code loads all three).
    Claude Code loads hooks from the folder's own checkout, so a worktree on a branch older
    than this feature never binds; spawn_unbound skips those spawns instead of crying wolf."""
    p = Path(folder)
    for d in (p, *p.parents):
        hook = d / "scripts" / "hooks" / "dev_universe_poke.py"
        if hook.is_file():
            try:
                if b"session_bound" not in hook.read_bytes():
                    return False
            except OSError:
                return False
            return any(_mentions_poke(s) for s in (d / ".claude" / "settings.json",
                                                   d / ".claude" / "settings.local.json", USER_SETTINGS))
        if (d / ".git").exists():
            return False
    return False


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

# cd inside the shell, not tmux -c: tmux expands #(...) in a -c folder and runs it.
CD_AND_EXEC = 'cd -- "$1" && shift && exec "$@"'


def spawn_argv(name: str, folder: str, claude_args: list[str], env_extra: dict[str, str], *,
               conf: Path | None, scope: bool, program: str = "claude") -> list[str]:
    tmux = ["tmux", "-L", name]
    if conf is not None:
        tmux += ["-f", str(conf)]
    envs = [f"{k}={v}" for k, v in sorted(env_extra.items())]
    # Same layout as resume.launch_argv: an argv list, a login shell for PATH, exec so the
    # claude() wrapper function is skipped and no second tmux is nested. The folder is a
    # plain argument to the shell, so tmux never reads it as a format.
    tmux += ["new-session", "-d", "-s", name, "-n", name, "--",
             "bash", "-lic", CD_AND_EXEC, "_", folder, "env", *envs, program, *claude_args]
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


def pane_alive(tmux: str, *, run=resume_mod._run) -> tuple[bool, str | None]:
    """(alive, last output). Alive: the session exists and its pane is not dead. The last
    output is read only while the pane still exists (a dead pane kept by remain-on-exit)."""
    if run(["tmux", "-L", tmux, "has-session", "-t", tmux]).returncode != 0:
        return False, None
    dead = run(["tmux", "-L", tmux, "display-message", "-p", "-t", tmux, "#{pane_dead}"])
    if dead.returncode == 0 and (dead.stdout or "").strip() != "1":
        return True, None
    cap = run(["tmux", "-L", tmux, "capture-pane", "-p", "-t", tmux])
    tail = "\n".join((cap.stdout or "").rstrip().split("\n")[-20:]) if cap.returncode == 0 else None
    run(["tmux", "-L", tmux, "kill-server"])
    return False, (tail or None)


def settle_check(tmux: str, *, sleep=time.sleep, alive=pane_alive) -> tuple[bool, str | None]:
    sleep(SETTLE_SECONDS)
    return alive(tmux)


_PANE_LOCKS: dict[str, threading.Lock] = {}
_PANE_LOCKS_GUARD = threading.Lock()


def _pane_lock(tmux: str) -> threading.Lock:
    with _PANE_LOCKS_GUARD:
        return _PANE_LOCKS.setdefault(tmux, threading.Lock())


class NotDelivered(RuntimeError):
    """The text was not sent, and the reason is one a person can act on."""


class Unclear(RuntimeError):
    """The text may have been sent. Repeating it could send it twice."""


# How Claude Code draws its input box: a border line, this mark, the text (over several rows), a border line.
# Its own suggestions are dim. In shell mode the mark is "!", and a dialog has no such box, so both read as
# "no box" and nothing is typed. A long text scrolls: the first rows leave, and the top border says "↑ 4 more".
BOX_MARK = "\N{HEAVY RIGHT-POINTING ANGLE QUOTATION MARK ORNAMENT}\N{NO-BREAK SPACE}"
BORDER = "\N{BOX DRAWINGS LIGHT HORIZONTAL}" * 3
SCROLLED = "\N{UPWARDS ARROW}"
_DIM_RE = re.compile(r"\x1b\[2m.*?(?:\x1b\[(?:0|22)?m|$)")
_SGR_RE = re.compile(r"\x1b\[[0-9;:]*m")
_PASTED_RE = re.compile(r"\[Pastedtext#\d+(?:\+\d+lines)?\]$")
VERIFY_TRIES, VERIFY_WAIT, REDRAW_WAIT = 20, 0.1, 0.5
SENT_TRIES = 100  # about 10 s: a loaded host can be slow to act on Enter


def _bare(text: str) -> str:
    """Without white space: the box wraps by whole words, so its spaces and line ends prove nothing."""
    return "".join(text.split())


def box_text(screen: str) -> tuple[str, bool] | None:
    """(the text in the input box without white space, whether its first rows are scrolled away), or None
    when no input box is on screen."""
    rows = [_SGR_RE.sub("", _DIM_RE.sub("", r)) for r in screen.splitlines()]
    edges = [i for i, r in enumerate(rows) if r.lstrip().startswith(BORDER)]
    for top, end in reversed(list(zip(edges, edges[1:]))):
        body = rows[top + 1:end]
        if body and body[0].startswith(BOX_MARK):
            return _bare("".join([body[0][len(BOX_MARK):], *body[1:]])), False
        if body and SCROLLED in rows[top]:
            return _bare("".join(body)), True
    return None


def box_holds(box: tuple[str, bool] | None, text: str, head: str) -> bool:
    """The box holds exactly this text: in full, scrolled to its end, or with the part after the header
    folded into "[Pasted text #1]" (Claude Code folds long text)."""
    if not box or not box[0]:
        return False
    got, scrolled = box
    if scrolled:
        return _bare(text).endswith(got)
    folded = _PASTED_RE.search(got)
    return got == _bare(text) or bool(folded and got[:folded.start()] == _bare(head) and text != head)


def type_into(tmux: str, text: str, *, run=resume_mod._run, sleep=time.sleep) -> None:
    """Send one line to the Claude session in a pane, never on top of a draft and never into a dialog.

    1. The screen is redrawn, and then the input box must be empty. Without the redraw the box can be a
       stale copy: root's power-cut broadcast scrolled and painted over about 90 of them on 2026-12-22.
    2. The leading "[from ...]" goes in, then the rest. After each, the box must hold exactly what was
       typed. That catches a person who types at the same moment, and a dialog that opened.
    3. Enter is sent on its own. Long text counts as a paste, and an Enter that arrives with it becomes a
       line break in the box. Then the box must be empty: that, and not tmux's answer, proves it was sent.

    Raises NotDelivered or another RuntimeError when nothing was sent, and Unclear when it may have been.
    Literal mode, so nothing in the text is a key name. One lock per pane."""
    if not live_mod.TMUX_NAME_RE.match(tmux or ""):
        raise ValueError(f"bad tmux name {tmux!r}")
    # One form for each accented letter, and no border character: both would make the box read differently.
    one_line = " ".join(unicodedata.normalize("NFC", text).replace(BORDER[0], "-").split())
    head, sep, rest = one_line.partition("] ")
    if not (one_line.startswith("[") and sep and rest):
        raise ValueError("a delivered line must start with a [sender] header")
    head += "]"

    def tmux_do(*argv: str) -> str:
        try:
            proc = run(["tmux", "-L", tmux, *argv])
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"tmux {argv[0]}: {type(exc).__name__}") from None
        if proc.returncode != 0:
            raise RuntimeError(((proc.stderr or proc.stdout or "").strip() or f"{argv[0]} failed")[:300])
        return proc.stdout or ""

    def put(s: str) -> None:
        # tmux reads an argument that ends in ';' as a command separator; '\\;' keeps the ';'.
        # "--" ends tmux's options, so text that starts with '-' is typed, not read as a flag.
        tmux_do("send-keys", "-t", tmux, "-l", "--", s[:-1] + "\\;" if s.endswith(";") else s)

    def box() -> tuple[str, bool] | None:
        return box_text(tmux_do("capture-pane", "-p", "-e", "-t", tmux))

    def wait_for(ok: Callable[[tuple[str, bool] | None], bool],
                 tries: int = VERIFY_TRIES) -> tuple[bool, tuple[str, bool] | None]:
        now = None
        for _ in range(tries):
            sleep(VERIFY_WAIT)
            now = box()
            if ok(now):
                return True, now
        return False, now

    def redraw() -> None:
        """Claude Code redraws everything when its window changes size: one row less, and back."""
        rows = int(tmux_do("display-message", "-p", "-t", tmux, "#{window_height}").strip())
        try:
            tmux_do("resize-window", "-t", tmux, "-y", str(rows - 1))
            sleep(REDRAW_WAIT)
        finally:
            tmux_do("resize-window", "-t", tmux, "-y", str(rows))
            tmux_do("set-option", "-w", "-u", "-t", tmux, "window-size")  # follow the attached window again
        sleep(REDRAW_WAIT)

    def clean_up(typed: str) -> str:
        """Erase what was typed, but only when it stands at the end of the box: a backspace must not eat
        someone's words or reach a dialog. Returns what to add to the reason."""
        try:
            now = box()
            if now is None or not now[0]:
                return "" if now else "; the message may still stand in its box, unsent"
            ours = box_holds(now, typed, head) or (not now[1] and now[0].endswith(_bare(typed)))
            if not ours:
                return "; the message stands in its box next to other text, unsent"
            tmux_do("send-keys", "-t", tmux, "-N", str(len(typed)), "BSpace")
            return ""
        except RuntimeError:
            return "; the message may still stand in its box, unsent"

    with _pane_lock(tmux):
        redraw()
        now = box()
        if now is None:
            raise NotDelivered("its input box is not on screen (a menu, or shell mode)")
        if now[0]:
            raise NotDelivered("there is an unsent draft in its input box")
        typed = ""
        try:
            for piece in (head, " " + rest):
                typed += piece
                put(piece)
                ok, now = wait_for(lambda b: box_holds(b, typed, head))
                if not ok and now and not now[0] and piece != head:
                    raise Unclear("its box became empty before Enter; someone may have sent it")
                if not ok:
                    raise NotDelivered("a dialog or menu opened" if now is None else "someone was typing in it"
                                       if now[0] else "the text did not arrive in its input box")
        except Unclear:
            raise
        except RuntimeError as exc:
            raise type(exc)(f"{exc}{clean_up(typed)}") from None
        failed = ""
        try:
            tmux_do("send-keys", "-t", tmux, "Enter")
        except RuntimeError as exc:  # tmux may have acted before it failed; the box tells
            failed = f" ({exc})"
        try:
            sent, _ = wait_for(lambda b: b is not None and not b[0], SENT_TRIES)
        except RuntimeError as exc:
            raise Unclear(f"Enter was pressed, but the box could not be read ({exc})") from None
        if sent:
            return
        # Never "not delivered" and no backspace here: a slow window may still act on that Enter.
        raise Unclear(f"Enter was pressed, but its box did not become empty{failed}")


def kill_tmux_server(tmux: str, *, run=resume_mod._run) -> None:
    """Stop a cc-* tmux server and everything in it. Quiet when it is already gone."""
    if live_mod.TMUX_NAME_RE.match(tmux or ""):
        run(["tmux", "-L", tmux, "kill-server"])


def _write_private(path: Path, text: str) -> None:
    """Replace a file's text through a temp file and a rename; mode 600."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ----- the control plane state and actions ----------------------------------------------

class Refused(Exception):
    def __init__(self, status: int, reason: str, detail: dict | None = None):
        super().__init__(reason)
        self.status, self.reason, self.detail = status, reason, detail or None


def links_ok(sessions: list[dict]) -> bool:
    """Most of the newest link rows are Claude Code's own copies. When few are, its transcript format changed
    (snapshot.py). Only the newest are judged: over the whole map, old rows hide a change for more than a day.
    Too few rows, no touch at all, or no new row while a session went on working, is not calm either."""
    hours: dict[str, list[int]] = {}
    for s in sessions:
        for hour, (touches, copies) in (s.get("pr_link_hours") or {}).items():
            got = hours.setdefault(hour, [0, 0])
            got[0], got[1] = got[0] + touches, got[1] + copies
    touches = rows = 0
    for hour in sorted(hours, reverse=True):
        touches, rows = touches + hours[hour][0], rows + sum(hours[hour])
        if rows >= LINKS_JUDGED:
            break
    worked = max((find_mod.ts(s.get("last_work_at")) for s in sessions), default=0.0)
    silent = worked - find_mod.ts(max(hours, default="") + ":00:00+00:00")
    return (rows >= LINKS_JUDGED and 0 < touches <= MAX_TOUCH_SHARE * rows
            and silent < HOURS_WITHOUT_LINKS * 3600)


def _delivery(tmux: str | None, unclear: str | None) -> dict:
    return {"delivered": None if unclear else True, "tmux": tmux, "note": unclear or "delivered does not mean read"}


class Control:
    """Everything the routes do, without HTTP. launch, type_text, live, snapshot and
    tmux_exists are injected so tests never start tmux or claude."""

    def __init__(self, state: Path | str | None = None, *, launch=launch_claude, type_text=type_into,
                 live: Callable[[], dict] = live_mod.live_sessions, snapshot: Callable[[], dict] | None = None,
                 tmux_exists: Callable[[str], bool] = live_mod.tmux_exists, clock: Callable[[], float] = time.time,
                 main_checkout: str = MAIN_CHECKOUT,
                 settle: Callable[[str], tuple[bool, str | None]] = settle_check,
                 kill_tmux: Callable[[str], None] = kill_tmux_server, projects_root: Path | str | None = None):
        self.state = default_state_dir(state)
        self.log = EventLog(self.state)
        # One cached fold of log.jsonl, advanced from its last offset (control/fold.py).
        self.fold = LogFold(self.log)
        # Edits live in edits.jsonl; the flagger reads it from a remembered offset.
        self.edit_tail = EditTail(EditLog(self.state))
        # Where Claude Code keeps transcripts (~/.claude/projects); budget facts fall back to them.
        self.projects_root = projects_root
        self.launch, self.type_text, self.live_source = launch, type_text, live
        self.snapshot_source = snapshot or self._read_snapshot
        self.tmux_exists, self.clock, self.main_checkout = tmux_exists, clock, main_checkout
        self.settle, self.kill_tmux = settle, kill_tmux
        self.lock = threading.Lock()
        # (kind, actor, session, text) -> (when, result) of what was typed in the last REPEAT_SECONDS.
        # Read back from the log at first use, so a restart does not forget it.
        self.delivered: dict[tuple, tuple[float, dict]] | None = None
        self.flag_cursor = 0
        self.recent_edits: list[dict] = []
        self.raised: dict[str, float] | None = None
        # flag kind -> count waiting for the next ping. A dict, so it stays small however many flags wait.
        self.pending_ping: dict[str, int] = {}
        self.last_ping = 0.0
        self.started = clock()
        self.ticks = 0  # finished flag ticks; /health reports it, install.sh waits for the first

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
        return self.fold.tangents()

    def spawn_bindings(self) -> dict[str, str]:
        return self.fold.bindings()

    def handoffs(self) -> list[dict]:
        return self.fold.handoffs()

    def find_command(self, command_id: str) -> dict | None:
        """The first `command` event for this command_id, from the cached fold."""
        return self.fold.find_command(command_id)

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
        """Temp file, then rename, so a reader never sees a half-written seat."""
        _write_private(self.state / "prime.json", json.dumps(seat, sort_keys=True))

    def lineage_map(self) -> dict[str, str]:
        """session id -> lineage, for every session that wrote or received a handoff."""
        bound = self.spawn_bindings()
        out: dict[str, str] = {}
        for h in self.handoffs():
            lineage = h.get("lineage")
            if not isinstance(lineage, str):
                continue
            if h.get("from_session"):
                out.setdefault(h["from_session"], lineage)
            sid = bound.get(h.get("spawn_id"))
            if sid:
                out.setdefault(sid, lineage)
        return out

    def pane_to_type(self, session_id: str | None, seat_tmux: str | None = None) -> str:
        """The pane of a session that is known to take typed text now, else Refused: with a dialog open,
        Enter answers it. Prime's seat is found by its pane, because /clear gives it a new session id."""
        live = self.live()
        if live.get("status") != "ok":
            raise Refused(502, "the list of running sessions is unavailable, so an open dialog could not be ruled out")
        sessions = [(s, (s.get("open") or {}).get("tmux")) for s in live.get("sessions") or []]
        got = next(((s, t) for s, t in sessions if session_id and s.get("session_id") == session_id), None)
        if got is None and seat_tmux is None:
            seat = self.prime()
            if seat.get("running") and session_id and seat.get("session_id") == session_id:
                seat_tmux = seat["tmux"]
        if got is None and seat_tmux:
            got = next(((s, t) for s, t in sessions if t == seat_tmux), None)
        if got is None:
            raise Refused(409, "that session is not running")
        s, tmux = got
        if not tmux:
            raise Refused(409, "that session is not in a cc-* tmux pane, so it cannot receive typed text")
        if s.get("status") not in TYPE_OK:
            raise Refused(409, f"that session is {s.get('status')} ({s.get('waiting_for') or 'no reason given'}); "
                               "typing now could answer its open dialog")
        return tmux

    def sessions_view(self) -> dict:
        snap = self.snapshot_source() or {}
        live = self.live()
        live_by = {s.get("session_id"): s for s in live.get("sessions") or [] if s.get("session_id")}
        frm = self.handoff_from()
        bound = self.spawn_bindings()
        handed = {bound[h["spawn_id"]]: h.get("at") for h in self.handoffs() if h.get("spawn_id") in bound}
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
                        "tmux": (lv.get("open") or {}).get("tmux") if lv else None, "handoff_from": frm.get(sid),
                        "handoff_at": handed.get(sid), "pr_touched": s.get("pr_touched") or {},
                        "last_work_at": s.get("last_work_at"),
                        "helper": bool(s.get("headless")) or bool(lv and lv.get("kind") == "background")})
        for sid, lv in live_by.items():
            if sid not in seen:
                out.append({"session_id": sid, "title": lv.get("name"), "workstream": None, "cwd": lv.get("cwd"),
                            "prs": [], "state": lv.get("status") or "live",
                            "tmux": (lv.get("open") or {}).get("tmux"), "handoff_from": frm.get(sid),
                            "handoff_at": handed.get(sid), "pr_touched": {}, "last_work_at": None,
                            "helper": lv.get("kind") == "background"})
        return {"live_status": live.get("status"), "map_built_at": snap.get("built_at"), "sessions": out,
                # Most link rows are Claude Code's own copies. When few are, its format changed (snapshot.py).
                "map_links_ok": links_ok(snap.get("sessions") or [])}

    def prime_cursor(self) -> int:
        return self.fold.prime_cursor()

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

    def check_folder(self, folder: Any) -> str:
        """The real path of a folder a session may start in: this repo's main checkout or one of
        its worktrees (snapshot.worktree_of), and it must exist. Anything else is refused."""
        from orion.dev_universe.snapshot import worktree_of

        if not isinstance(folder, str) or not folder.strip() or not os.path.isabs(folder):
            raise Refused(400, "folder must be an absolute path")
        real = os.path.realpath(folder)
        if not os.path.isdir(real):
            raise Refused(400, f"folder does not exist: {folder}")
        main = os.path.realpath(self.main_checkout)
        wt = worktree_of(real)
        roots = [main]
        # A worktree root must hold a .git (a file in a linked worktree), so a stray folder named
        # like a worktree is not enough.
        if wt and os.path.exists(os.path.join(wt[2], ".git")):
            roots.append(wt[2])
        if not any(real == r or real.startswith(r + "/") for r in roots):
            raise Refused(400, f"folder {folder} is not this repo's main checkout or one of its worktrees")
        return real

    def spawn(self, prompt: str, folder: str, *, actor: str, cls: str, command_id: str,
              from_node: str | None = None, seat: str | None = None, claude_extra: list[str] | None = None,
              name: str | None = None, fail_kind: str = "spawn_failed", fail_fields: dict | None = None) -> dict:
        """Start claude with this first prompt in a new cc-* tmux. Refused(502) when tmux did not
        start or claude died within SETTLE_SECONDS; a death is logged as fail_kind."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise Refused(400, "prompt is empty")
        folder = self.check_folder(folder)
        args = [*(claude_extra or []), "--", prompt]  # "--": a prompt that starts with '-' is not an option
        size = sum(len(a.encode()) for a in args) + len(folder.encode())
        if size > MAX_SPAWN_ARG_BYTES:
            raise Refused(400, f"prompt, extra args and folder are {size} bytes; the limit is {MAX_SPAWN_ARG_BYTES}")
        spawn_id = "sp-" + uuid.uuid4().hex[:12]
        env = {"ORION_DEV_UNIVERSE_SPAWN": spawn_id}
        if seat == "prime":
            env["ORION_DEV_UNIVERSE_SEAT"] = "prime"
        try:
            got = self.launch(args, folder, env, **({"name": name} if name else {}))
        except ValueError as exc:
            raise Refused(400, str(exc)) from None
        except RuntimeError as exc:
            raise Refused(502, f"tmux did not start: {exc}") from None
        except Exception as exc:  # any other launch failure: nothing started that we know of
            raise Refused(502, f"tmux did not start: {type(exc).__name__}: {exc}"[:300]) from None
        tmux = got.get("tmux") if isinstance(got, dict) else None
        try:
            alive, last = self.settle(tmux) if tmux else (False, None)
            if not alive:
                self._append(fail_kind, actor, cls, command_id, spawn_id=spawn_id, folder=folder, tmux=tmux,
                             seat=seat, last_output=(last or "")[-2000:] or None, **(fail_fields or {}))
                raise Refused(502, f"claude exited within {SETTLE_SECONDS:g} s of starting in tmux {tmux}"
                              + (f"; last output: {last[-500:]}" if last else "; its last output is gone"))
            self._append("spawned", actor, cls, command_id, spawn_id=spawn_id, folder=folder, tmux=tmux,
                         from_node=from_node, seat=seat, binds=can_bind(folder))
        except Refused:
            raise
        except Exception as exc:
            # The check or the log write broke after tmux started. Stop that tmux, so no
            # unrecorded worker keeps running, and tell the caller.
            if tmux:
                try:
                    self.kill_tmux(tmux)
                except Exception:
                    pass
            raise Refused(502, f"spawn failed after tmux {tmux} started: {type(exc).__name__}: {exc}"[:300]) from None
        return {"spawn_id": spawn_id, "tmux": tmux, "scope": got.get("scope")}

    def deliver(self, session_id: str, text: str, *, actor: str, cls: str, command_id: str,
                kind: str = "message_delivered") -> dict:
        if not isinstance(text, str) or not text.strip():
            raise Refused(400, "text is empty")
        if len(text) > MAX_MESSAGE_CHARS:
            raise Refused(400, f"text is longer than {MAX_MESSAGE_CHARS} characters")
        now, key = self.clock(), (kind, actor, session_id, text)
        if self.delivered is None:
            self.delivered = {(e["kind"], e.get("actor"), e.get("to_session"), e.get("text")):
                              (ts_of(e) or 0.0, _delivery(e.get("tmux"), e.get("unclear")))
                              for e in self.log.all() if e.get("kind") in ("message_delivered", "handoff_asked")}
        self.delivered = {k: v for k, v in self.delivered.items() if now - v[0] < REPEAT_SECONDS}
        if key in self.delivered:
            return {**self.delivered[key][1], "repeat": True}
        tmux = self.pane_to_type(session_id)
        unclear = None
        try:
            self.type_text(tmux, from_line(actor, command_id, text))
        except NotDelivered as exc:
            raise Refused(409, f"not delivered to {tmux}: {exc}") from None
        except Unclear as exc:  # remembered like a success, so a retry does not send it twice
            unclear = f"it may have been sent: {exc}"
        except (ValueError, RuntimeError) as exc:
            raise Refused(502, f"could not type into {tmux}: {exc}") from None
        self.delivered[key] = (now, _delivery(tmux, unclear))
        self._append(kind, actor, cls, command_id, to_session=session_id, tmux=tmux, text=text,
                     **({"unclear": unclear} if unclear else {}))
        return _delivery(tmux, unclear)

    def _budget_facts(self, session_id: str, *, prime: bool = False) -> dict:
        """The predecessor's budget kind, prompts, context tokens and their share of a window, the window that
        share was taken over, the reason the trigger fired, whether the context latch held, the prompts the
        control plane typed (not counted), and where they
        came from (facts_source): the predecessor's own transcript read with budget.py ("transcript"),
        else what the budget hook last saved ("hook_state"), else nulls ("none").

        The transcript comes first because the hook's file can be old: after a tool call the hook skips
        a session outside a cc-* tmux, and a call that finds the session's lock busy. The read continues
        from the hook's saved scan, so only new lines are read and the highest context seen is kept."""
        from orion.dev_universe.control import budget as budget_mod

        try:
            st = json.loads((self.state / "budget" / f"{session_id}.json").read_text())
        except (OSError, ValueError):
            st = {}
        st = st if isinstance(st, dict) else {}
        last = st.get("last") if isinstance(st.get("last"), dict) else {}
        try:
            path = budget_mod.find_transcript(session_id, self.projects_root)
            if path is not None:
                saved = st.get("scan")
                scan = budget_mod.scan_transcript(path, {**budget_mod.new_scan(), **saved} if isinstance(saved, dict) else None)
                # The handoff prompts are already in the transcript, so none is pending.
                seat = "prime" if prime or last.get("kind") == "prime" else None
                ev = budget_mod.evaluate(scan, seat=seat, pending_prompt=False)
                return {"budget_kind": ev["kind"], "prompts": ev["prompts"],
                        "context_tokens": ev["context_tokens"], "context_share": ev["context_share"],
                        "window": ev["window"], "reason": ev["reason"], "context_latched": ev["context_latched"],
                        "machine_prompts": scan.get("machine_prompts"), "facts_source": "transcript"}
        except Exception as exc:  # the facts are a record, never a reason to fail a handoff
            print(f"budget facts from transcript failed for {session_id}: {exc}", flush=True)
        if last:
            scan = st.get("scan") if isinstance(st.get("scan"), dict) else {}
            return {"budget_kind": last.get("kind"), "prompts": last.get("prompts"),
                    "context_tokens": last.get("context_tokens"), "context_share": last.get("context_share"),
                    "window": last.get("window"), "reason": last.get("reason"),
                    "context_latched": bool(st.get("context_latched") or last.get("context_latched")),
                    "machine_prompts": scan.get("machine_prompts"), "facts_source": "hook_state"}
        return {"budget_kind": None, "prompts": None, "context_tokens": None, "context_share": None,
                "window": None, "reason": None, "context_latched": None, "machine_prompts": None, "facts_source": "none"}

    def submit_handoff(self, page_path: str, *, actor: str, cls: str, command_id: str) -> dict:
        root = (self.state / "handoff").resolve()
        try:
            path = Path(page_path).expanduser().resolve()
        except (OSError, RuntimeError, TypeError):
            raise Refused(400, "page_path is not a path") from None
        if root not in path.parents or path.suffix != ".md":
            raise Refused(400, f"the page must be a .md file under {root}")
        # Checked before the page is read: a successful submit rewrites '- new:' lines into ids, so
        # a retry after a CLI timeout carries a new command_id. The same actor gets the first result.
        done = [h for h in self.handoffs() if h.get("page_path") == str(path)]
        if done:
            if done[0].get("actor") == actor:
                return {**self._handoff_result(done[0]), "repeat": True}
            raise Refused(409, f"this page already handed off (spawn {done[0].get('spawn_id')}); "
                               "write a new page with scripts/universe handoff new")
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
        # The Prime seat always starts in the main checkout, whatever the page says.
        folder = self.check_folder(self.main_checkout if prime_handoff else self._folder_of(meta.get("worktree")))
        # A successor in a checkout whose own hooks cannot log session_bound (a branch older than
        # this feature) would never join its predecessor on the map and nothing would flag it.
        if not can_bind(folder):
            raise self._refuse_handoff(actor, cls, command_id, from_session, meta, folder,
                                       f"{folder} has no hook that binds a successor (its branch predates the "
                                       "Claude universe handoff); merge main into that worktree first")
        # One live successor per session. A predecessor left open must not start a second worker
        # in the same lineage: same_file exempts one lineage, so the two could clobber unseen.
        for h in self.handoffs():
            if h.get("from_session") == from_session:
                prev = self._handoff_result(h).get("tmux")
                if prev and self.tmux_exists(prev):
                    raise self._refuse_handoff(actor, cls, command_id, from_session, meta, folder,
                                               f"this session already handed off to tmux {prev}. Continue there if "
                                               f"that tmux is still up. To see whether it is stuck or working: tmux -L {prev} "
                                               f"capture-pane -p -t {prev}. To clear it and turn the handoff note back on: "
                                               f"scripts/universe handoff stop --session {from_session}. "
                                               f"To kill it yourself: tmux -L {prev} kill-server")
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
        # Ids for every '- new:' and '  - sub:' line, in page order, so the successor can second any of them.
        line_ids = [i for t, tid, subs in plan for i in ([tid] if t["op"] == "new" else []) + subs]
        text_out = handoff_mod.assign_ids(text, line_ids)
        lineage = str(meta["lineage"])
        # The successor reads the page from disk, so the ids go in before it starts.
        _write_private(path, text_out)
        prompt = handoff_prompt(lineage, path)
        fail = {"lineage": lineage, "from_session": from_session, "page_path": str(path), "prime": prime_handoff}
        try:
            if prime_handoff:
                got = self.spawn(prompt, folder, actor=actor, cls=cls, command_id=command_id, seat="prime",
                                 claude_extra=["--append-system-prompt", PRIME_ROLE], name=self._prime_name(),
                                 fail_kind="handoff_failed", fail_fields=fail)
            else:
                got = self.spawn(prompt, folder, actor=actor, cls=cls, command_id=command_id,
                                 fail_kind="handoff_failed", fail_fields=fail)
        except Exception as exc:
            # Nothing was handed off: put the page back as written, so a retry parses the same lines.
            # spawn already stopped any tmux it started; no tangent is parked.
            try:
                _write_private(path, text)
            except OSError:
                pass
            if isinstance(exc, Refused):
                raise
            raise Refused(502, f"handoff spawn failed: {type(exc).__name__}: {exc}"[:300]) from None
        if prime_handoff:
            self._write_prime({"tmux": got["tmux"], "spawn_id": got["spawn_id"], "started_at": self.clock(),
                               "follows": from_session})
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
                     lineage=lineage, spawn_id=got["spawn_id"], tmux=got["tmux"], page_path=str(path), worktree=folder,
                     prs=meta.get("prs") or [], parked=parked, seconded=seconded, prime=prime_handoff,
                     **self._budget_facts(from_session, prime=prime_handoff))
        # The budget hook reads this and stops nudging the predecessor.
        try:
            mark = self.state / "budget" / f"{from_session}.handed_off"
            mark.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _write_private(mark, got["spawn_id"] + "\n")
        except OSError as exc:
            print(f"handed-off marker for {from_session} not written: {exc}", flush=True)
        return self._handoff_result({"spawn_id": got["spawn_id"], "tmux": got["tmux"], "lineage": lineage,
                                     "parked": parked, "seconded": seconded, "page_path": str(path)})

    def _refuse_handoff(self, actor: str, cls: str, command_id: str, from_session: str, meta: dict,
                        folder: str, reason: str) -> "Refused":
        """Log a refused handoff (the digest shows it, so a stalled lineage is visible) and return the 409."""
        try:
            self._append("handoff_refused", actor, cls, command_id, session_id=from_session,
                         from_session=from_session, lineage=str(meta.get("lineage")), worktree=folder, reason=reason)
        except Exception as exc:  # the refusal still stands
            print(f"handoff_refused not logged: {exc}", flush=True)
        return Refused(409, reason)

    def _handoff_result(self, h: dict) -> dict:
        """The submit result, from a result dict or a logged handoff event."""
        tmux = h.get("tmux")
        if not tmux and h.get("spawn_id"):  # a handoff logged before tmux was kept on it
            tmux = self.fold.spawned_tmux(h["spawn_id"])
        return {"spawn_id": h.get("spawn_id"), "tmux": tmux, "lineage": h.get("lineage"),
                "parked": list(h.get("parked") or []), "seconded": list(h.get("seconded") or []),
                "page_path": h.get("page_path")}

    def _clear_handed_off(self, sid: str) -> bool:
        """Remove the marker that silences the handoff note. True only when it is gone."""
        mark = self.state / "budget" / f"{sid}.handed_off"
        try:
            mark.unlink(missing_ok=True)
        except OSError as exc:
            print(f"handed-off marker for {sid} not removed: {exc}", flush=True)
        return not mark.exists()

    def _refusal_current(self, sid: str) -> bool:
        """True when the latest handoff event for this session is still a refusal.
        A later handoff or successor_stopped clears it. Same rule as snapshot.latest_refusals."""
        current = False
        for e in self.log.all():
            if e.get("from_session") != sid:
                continue
            kind = e.get("kind")
            if kind == "handoff_refused":
                current = True
            elif kind in ("handoff", "successor_stopped"):
                current = False
        return current

    def _stop_row(self, h: dict, tmux: str, bound: dict[str, str]) -> dict:
        """What a stop records about one follow-up. No pane text: that screen can hold a trust
        prompt or a limit menu, and the command's output lands in the predecessor's transcript."""
        spawn = h.get("spawn_id")
        succ = bound.get(spawn) if isinstance(spawn, str) else None
        folder = h.get("worktree")
        resume = None
        if isinstance(succ, str) and succ and isinstance(folder, str) and folder.strip():
            resume = f"cd {shlex.quote(folder)} && claude --resume {shlex.quote(succ)}"
        return {"tmux": tmux, "spawn_id": spawn, "session_id": succ, "resume": resume}

    def stop_successor(self, session_id: Any, *, actor: str, cls: str, command_id: str) -> dict:
        """Stop every live successor tmux of this session and turn its handoff note back on.

        A stuck successor (a trust prompt, a limit menu) keeps its tmux, so every later
        handoff is refused. Killing it, or finding it already gone, and removing
        budget/<session>.handed_off lets the budget hook nudge again. A kill that leaves
        a tmux up does not clear the marker or the star. nudge is true only when the
        marker is actually gone. execute only: the route refuses Prime."""
        sid = self.own_session(actor, session_id)
        if not sid:
            raise Refused(400, "handoff stop needs the predecessor session id")
        live: list[tuple[dict, str]] = []
        had_handoff = False
        for h in self.handoffs():
            if h.get("from_session") != sid:
                continue
            had_handoff = True
            prev = self._handoff_result(h).get("tmux")
            if isinstance(prev, str) and prev and self.tmux_exists(prev):
                live.append((h, prev))
        mark = self.state / "budget" / f"{sid}.handed_off"
        if not live and not mark.exists() and not (had_handoff and self._refusal_current(sid)):
            raise Refused(409, f"session {sid} has no live successor to stop")
        bound = self.spawn_bindings()
        stopped, failed = [], []
        for h, tmux in live:
            row = self._stop_row(h, tmux, bound)
            try:
                self.kill_tmux(tmux)
            except Exception as exc:
                failed.append({**row, "error": f"{type(exc).__name__}: {exc}"[:300]})
                continue
            if self.tmux_exists(tmux):
                failed.append({**row, "error": "tmux still exists after kill"})
                continue
            stopped.append(row)
        if failed:
            # Not successor_stopped: that event clears the star, and a successor is still up.
            self._append("successor_stop_partial", actor, cls, command_id, session_id=sid, from_session=sid,
                         stopped=stopped, failed=failed)
            names = ", ".join(f"{row['tmux']} ({row['error']})" for row in failed)
            raise Refused(502, f"could not stop every successor: {names}"[:300],
                          detail={"stopped": stopped, "failed": failed})
        nudge = self._clear_handed_off(sid)
        self._append("successor_stopped", actor, cls, command_id, session_id=sid, from_session=sid,
                     stopped=stopped, nudge=nudge, already_gone=not stopped)
        return {"session_id": sid, "stopped": stopped, "nudge": nudge, "already_gone": not stopped}

    def _folder_of(self, worktree: Any) -> str:
        if not isinstance(worktree, str) or not worktree.strip():
            return self.main_checkout
        w = worktree.strip()
        if not os.path.isabs(w):
            w = os.path.normpath(os.path.join(self.main_checkout, w))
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

    def own_session(self, actor: str, session_id: Any) -> str | None:
        """The session an event is about. A session and Prime may speak only for themselves;
        juniper and hook may name any session."""
        if session_id is not None and (not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id)):
            raise Refused(400, "session_id must be letters, digits, '_' or '-'")
        if actor.startswith("session:"):
            own = actor[len("session:"):]
        elif actor == "prime":
            own = self.prime().get("session_id")
            if not own:
                if session_id is None:
                    return None
                raise Refused(403, "the Prime seat's session id is not known yet, so prime cannot name a session")
        else:
            return session_id
        if session_id is not None and session_id != own:
            raise Refused(403, f"{actor} may post only for its own session")
        return own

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
        """Read new log and edit lines, raise new flags, ping Prime at most once per PING_SECONDS.
        Both files are read from the offset the last tick reached; only the last
        EDIT_MEMORY_SECONDS of edits stay in memory."""
        now = self.clock()
        with self.lock:
            if self.raised is None:
                self.raised = self.fold.flag_causes()
            lineages = self.lineage_map()
            events, self.flag_cursor = self.log.read_since(self.flag_cursor)
            new_edits = self.edit_tail.read_new()
            extra: list[dict] = []
            gap = self.edit_tail.gap
            if gap:
                self.edit_tail.gap = None
                extra.append({"flag": "edit_gap", "cause": f"edit_gap:{gap['file_inode']}:{gap['lost_after_byte']}",
                              "sessions": [], "text": gap["note"], "lost_after_byte": gap["lost_after_byte"]})
            for sp in self.fold.unbound_spawns(older_than=now - UNBOUND_SECONDS,
                                               newer_than=self.started - UNBOUND_LOOKBACK_SECONDS):
                extra.append({"flag": "spawn_unbound", "cause": f"spawn_unbound:{sp['spawn_id']}", "sessions": [],
                              "spawn_id": sp["spawn_id"], "tmux": sp["tmux"],
                              "text": f"spawn {sp['spawn_id']} in tmux {sp['tmux']} has run no turn after "
                                      f"{int(UNBOUND_SECONDS)} s (a trust prompt, or stuck)"})
            oldest = max(self.started - FLAG_LOOKBACK_SECONDS, now - EDIT_MEMORY_SECONDS)
            fresh = [e for e in events if (ts_of(e) or 0) >= self.started - FLAG_LOOKBACK_SECONDS]
            self.recent_edits = [e for e in self.recent_edits if (ts_of(e) or 0) >= now - EDIT_MEMORY_SECONDS]
            # Edit lines in log.jsonl come from before edits.jsonl existed; both are read.
            self.recent_edits += [e for e in fresh + new_edits
                                  if e.get("kind") == "edit" and (ts_of(e) or 0) >= oldest]
            others = [e for e in fresh if e.get("kind") != "edit"]
            live = self.live()
            live_ids = ({s.get("session_id") for s in live.get("sessions") or []}
                        if live.get("status") == "ok" else None)
            found = flags_mod.new_flags(self.recent_edits + others, live_ids=live_ids, raised=self.raised, now=now,
                                        lineages=lineages)
            for f in extra:  # raised once per cause, like every non-same_file flag
                if f["cause"] not in self.raised:
                    self.raised[f["cause"]] = now
                    found.append(f)
            for f in found:
                self._append("flag", "hook", "observe", None, **f)
                # Move the kind to the end, so the ping names the newest kind.
                if f["flag"] not in NO_PING_FLAGS:
                    self.pending_ping[f["flag"]] = self.pending_ping.pop(f["flag"], 0) + 1
        self._ping_prime(now)  # outside the lock: it reads every session and types, which takes seconds
        self.ticks += 1
        return found

    def _ping_prime(self, now: float) -> None:
        """Type the newest waiting flag kind to Prime. Only the flag loop calls this."""
        if not self.pending_ping or now - self.last_ping < PING_SECONDS:
            return
        seat = self.prime()
        if not seat.get("running"):
            return
        kind = next(reversed(self.pending_ping))
        self.last_ping = now  # a refused ping waits a full interval too
        try:
            self.type_text(self.pane_to_type(None, seat["tmux"]), ping_line(kind))
        except Unclear as exc:
            print(f"prime ping may not have arrived: {exc}", flush=True)
        except (Refused, ValueError, RuntimeError) as exc:
            print(f"prime ping failed: {exc}", flush=True)
            return
        self.pending_ping = {}
        self._append("prime_pinged", "hook", "observe", None, flag=kind, tmux=seat["tmux"])


# ----- HTTP -------------------------------------------------------------------------------

def allowed_hosts(port: int) -> frozenset[str]:
    return frozenset({f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"})


def started_commit(repo: Path = Path(__file__).resolve().parents[3]) -> str | None:
    """The git commit this process's code was loaded from, so /health proves which build runs."""
    try:
        p = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=10", "HEAD"], capture_output=True,
                           text=True, timeout=5)
        return p.stdout.strip() or None if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def make_app(control: Control, *, token: Callable[[], str], prime_token: Callable[[], str],
             flag_seconds: float | None = FLAG_SECONDS) -> web.Application:
    commit = started_commit()
    cmd_lock = asyncio.Lock()
    type_lock = asyncio.Lock()  # typing takes seconds, so it must not hold up a handoff or a spawn

    def who(request: web.Request) -> str | None:
        got = request.headers.get("X-DU-Token", "")
        if got and hmac.compare_digest(got.encode(), token().encode()):
            return "full"
        if got and hmac.compare_digest(got.encode(), prime_token().encode()):
            return "prime"
        return None

    async def command(request: web.Request, required: str | Callable[[dict], str],
                      fn: Callable[[dict, str, str, str], dict], lock: asyncio.Lock | None = None) -> web.Response:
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
        elif actor == "prime":  # a "[from prime]" line can carry her deploy yes, so only the seat's token types one
            return web.json_response({"error": "actor prime needs the Prime seat's own token"}, status=403)
        need = required(body) if callable(required) else required
        if CLASS_RANK[cls] < CLASS_RANK[need]:
            return web.json_response({"error": f"this needs authority_class {need}, got {cls}"}, status=403)
        route = f"{request.method} {request.path}"
        async with lock or cmd_lock:
            prior = await asyncio.to_thread(control.find_command, cid)
            if prior is not None:
                # A command_id belongs to one route, one actor and one token holder.
                if (prior.get("route"), prior.get("actor"), prior.get("holder")) != (route, actor, holder):
                    return web.json_response({"error": "this command_id was used for another route, actor or "
                                                       "token"}, status=409)
                return web.json_response({**(prior.get("result") or {}), "repeat": True},
                                         status=int(prior.get("status") or 200))
            try:
                result, status = await asyncio.to_thread(fn, body, actor, cls, cid), 200
            except Refused as exc:
                result, status = {"error": exc.reason, **(exc.detail or {})}, exc.status
            # Only a success is remembered. Every 4xx is refused before any side effect, and a
            # 5xx is transient, so a retry of either runs again (a missing folder made later, say).
            if 200 <= status < 300:
                await asyncio.to_thread(control.log.append, "command", actor=actor, authority_class=cls,
                                        command_id=cid, route=route, holder=holder, status=status, result=result)
        return web.json_response(result, status=status)

    async def health(_):
        return web.json_response({"ok": True, "cursor": control.log.size(), "flag_ticks": control.ticks,
                                  "commit": commit})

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
            sid, b.get("text"), actor=a, cls=c, command_id=i), type_lock)

    async def post_ask_handoff(request):
        sid = request.match_info["sid"]
        return await command(request, "coordinate", lambda b, a, c, i: control.deliver(
            sid, handoff_mod.HANDOFF_INSTRUCTION, actor=a, cls=c, command_id=i, kind="handoff_asked"), type_lock)

    async def post_handoffs(request):
        return await command(request, "coordinate", lambda b, a, c, i: control.submit_handoff(
            b.get("page_path"), actor=a, cls=c, command_id=i))

    async def post_handoff_stop(request):
        return await command(request, "execute", lambda b, a, c, i: control.stop_successor(
            b.get("session_id"), actor=a, cls=c, command_id=i))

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
                   "prime_read": "observe", "tell_asked": "observe"}

    async def post_events(request):
        def fn(body, actor, cls, cid):
            kind = body.get("kind")
            sid = control.own_session(actor, body.get("session_id"))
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
            if kind == "tell_asked":  # a tell that sent nothing; a later message_delivered shows what came of it
                q, why, named = body.get("query"), body.get("why"), body.get("named")
                if not isinstance(q, str) or not isinstance(why, str) or not isinstance(named, list):
                    raise Refused(400, "tell_asked needs query, why and named")
                return control._append("tell_asked", actor, cls, cid, session_id=sid, query=q[:200], why=why[:500],
                                       named=[str(x)[:64] for x in named[:20]])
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

    @web.middleware
    async def host_check(request, handler):
        # Only a loopback Host for the port this server listens on. A web page that rebinds a
        # name to 127.0.0.1 sends its own name as Host, so it is refused (DNS rebinding).
        sock = request.transport.get_extra_info("sockname") if request.transport else None
        port = sock[1] if isinstance(sock, tuple) and len(sock) >= 2 else PORT
        if request.host not in allowed_hosts(port):
            return web.json_response({"error": f"Host {request.host!r} is not allowed"}, status=403)
        return await handler(request)

    app = web.Application(middlewares=[host_check])
    if flag_seconds:
        app.on_startup.append(flag_loop)
        app.on_cleanup.append(stop_flag_loop)
    app.add_routes([
        web.get("/health", health),
        web.get("/sessions", get_sessions), web.post("/sessions", post_sessions),
        web.post("/sessions/{sid}/message", post_message), web.post("/sessions/{sid}/handoff", post_ask_handoff),
        web.post("/handoffs", post_handoffs), web.post("/handoffs/stop", post_handoff_stop),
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
