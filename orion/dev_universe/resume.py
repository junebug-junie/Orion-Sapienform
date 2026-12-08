"""Start an ended Claude or Cursor session again, inside a new cc-* tmux server, so the
browser terminal (/term) can open it. Used by serve.py's POST /resume, which checks the
pairing key, Origin, Host and a page token first.

Same layout as the shell wrapper (scripts/claude_tmux.bash): one tmux server per session,
named cc-<folder slug>-<4 hex>, with ~/.config/orion/claude-tmux.conf (prefix key off,
pane-died brief hook) when it is installed. The command is an argv list, never a shell
string: the session id is checked against the UUID shape and the folder comes from the
snapshot, not from the browser.

The tmux server is started through `systemd-run --user --scope` when that works, so it
lives in its own scope: restarting the map server's systemd unit must not kill the
Claude sessions it started. Without a user systemd, tmux is started directly.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from orion.dev_universe.live import TMUX_NAME_RE
from orion.dev_universe.sessions_table import SESSION_ID_RE, resume_argv

DEFAULT_CONF = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "orion" / "claude-tmux.conf"


def cc_name(folder: str, rand: Callable[[], int] = lambda: secrets.randbelow(0x10000)) -> str:
    """cc-<slug>-<4 hex>, the same shape __orion_cc_name makes in claude_tmux.bash."""
    base = os.path.basename(folder.rstrip("/")) or "main"
    slug = "main" if base == "Orion-Sapienform" else (base[len("Orion-Sapienform-"):] if base.startswith("Orion-Sapienform-") else base)
    slug = re.sub(r"[^A-Za-z0-9_-]", "-", slug)[:40] or "main"
    return f"cc-{slug}-{rand():04x}"


def launch_argv(name: str, folder: str, source: str, session_id: str, *, conf: Path | None,
                scope: bool) -> list[str]:
    tmux = ["tmux", "-L", name]
    if conf is not None:
        tmux += ["-f", str(conf)]
    tmux += ["new-session", "-d", "-s", name, "-n", name, "-c", folder, "--", *resume_argv(source, session_id)]
    if scope:
        return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=orion-{name}", *tmux]
    return tmux


def _run(argv: list[str]) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}
    return subprocess.run(argv, capture_output=True, text=True, timeout=20, env=env)


def launch(source: str, session_id: str, folder: str, *, run=_run, conf: Path | None = DEFAULT_CONF,
           exists: Callable[[str], bool] | None = None, use_scope: bool | None = None) -> dict:
    """Start the session; return {"tmux", "scope"}. Raises ValueError for a bad request and
    RuntimeError when tmux did not come up."""
    if not SESSION_ID_RE.match(session_id or ""):
        raise ValueError("not a session id")
    if source not in ("claude", "cursor"):
        raise ValueError("unknown source")
    if not folder or not os.path.isabs(folder) or not os.path.isdir(folder):
        raise ValueError(f"folder does not exist: {folder}")
    conf = conf if conf is not None and conf.is_file() else None
    exists = exists or (lambda n: run(["tmux", "-L", n, "has-session"]).returncode == 0)
    name = cc_name(folder)
    for _ in range(5):
        if not exists(name):
            break
        name = cc_name(folder)
    if not TMUX_NAME_RE.match(name):
        raise ValueError(f"bad tmux name {name}")
    scope = shutil.which("systemd-run") is not None if use_scope is None else use_scope
    proc = run(launch_argv(name, folder, source, session_id, conf=conf, scope=scope))
    if proc.returncode != 0 and scope:
        # No user systemd bus (e.g. started from a plain SSH shell without linger): start tmux directly.
        scope = False
        proc = run(launch_argv(name, folder, source, session_id, conf=conf, scope=False))
    if proc.returncode != 0:
        raise RuntimeError(((proc.stderr or proc.stdout or "").strip() or f"tmux exit {proc.returncode}")[:300])
    if not exists(name):
        raise RuntimeError("tmux started but the session is gone (the command exited at once)")
    return {"tmux": name, "scope": scope}
