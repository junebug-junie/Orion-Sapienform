#!/usr/bin/env python3
"""Claude Code UserPromptSubmit and PostToolUse hook: tell a long session to hand off to a fresh one.

It counts this session's typed prompts and context use (orion/dev_universe/control/budget.py).
Past budget, it adds a note to the turn: finish the current step, then run
`scripts/universe handoff new` and `scripts/universe handoff submit`. After the first note it repeats at most every second prompt.
Once the context trigger fires it stays fired for that session, even after a compaction shrinks
the context.

After a tool call it checks the context only, never the prompt budget: a session that works for
hours between prompts would otherwise compact before anyone told it to hand off (issue #5229).
That note repeats only after the context moved by 20,000 tokens. A subagent's tool calls carry
the parent's session id plus an agent_id; they are skipped, since a subagent must not hand off
its parent.

It never blocks a prompt. Any error: no output, exit 0, and one line in
~/.orion/dev-universe/budget/hook_errors.log (the error's type and the payload's size, never its
text). It reads only the new part of the
transcript each time (the scan state is kept per session in
~/.orion/dev-universe/budget/<session>.json), so it stays fast on a large transcript.

When it does nothing at all:
- the control plane was never installed: no ~/.orion/dev-universe/control.token (the
  control plane writes it at start). This covers Orion's containers, which have no control plane.
- ORION_DEV_UNIVERSE_HANDOFF=0, or the file ~/.orion/dev-universe/handoff.off (kill switch).
- Orion's own turns: ORION_FCC_SUBPROCESS is set.
- after a tool call, a session that is not in a managed cc-* tmux (see below).
- a headless run: CLAUDE_CODE_ENTRYPOINT or the transcript's entrypoint starts with "sdk".

When it counts but never nudges:
- the session is not in a managed cc-* tmux. The note is added only when TMUX is set and its
  socket's file name matches ^cc-[A-Za-z0-9_-]+$: Juniper's wrapped interactive sessions,
  Resume, and the successors and Prime seat the control plane starts. Anything else (a bare
  terminal, a script, `claude -p` under another tmux) is never nudged.
- the control plane does not answer GET /health within 0.3 s (DU_CONTROL_URL overrides the
  address), since the handoff it asks for would fail.

The Prime seat (ORION_DEV_UNIVERSE_SEAT=prime) gets its own budget (10 prompts) instead of the
worker budgets. ORION_DEV_UNIVERSE_STATE overrides the folder (tests).
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
MANAGED_TMUX_RE = re.compile(r"^cc-[A-Za-z0-9_-]+$")
STDIN_LIMIT = 1 << 25  # a PostToolUse payload carries the tool's whole response
ERROR_LOG_LIMIT = 1 << 20
CONTROL_URL = "http://127.0.0.1:8791"
HEALTH_TIMEOUT_SECONDS = 0.3


def _state(env) -> Path:
    raw = env.get("ORION_DEV_UNIVERSE_STATE")
    return Path(raw) if raw else Path.home() / ".orion" / "dev-universe"


def _headless(entrypoint) -> bool:
    return isinstance(entrypoint, str) and entrypoint.startswith("sdk")


def switched_off(env, state: Path) -> bool:
    """True when the hook must do nothing: Orion's own turn, no control plane installed, or a kill switch."""
    if env.get("ORION_FCC_SUBPROCESS"):
        return True
    if not (state / "control.token").is_file():
        return True
    if str(env.get("ORION_DEV_UNIVERSE_HANDOFF", "")).strip() == "0":
        return True
    return (state / "handoff.off").exists()


def managed_tmux(env) -> bool:
    """TMUX is "<socket path>,<pid>,<session>". Managed: the socket file is named cc-*."""
    raw = env.get("TMUX")
    if not isinstance(raw, str) or not raw:
        return False
    sock = raw.split(",", 1)[0]
    return bool(MANAGED_TMUX_RE.match(os.path.basename(sock)))


def control_up(env) -> bool:
    """GET /health answers 200 within HEALTH_TIMEOUT_SECONDS. No proxy, ever: it is loopback."""
    import urllib.request

    url = (env.get("DU_CONTROL_URL") or CONTROL_URL).rstrip("/") + "/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=HEALTH_TIMEOUT_SECONDS) as resp:
            return resp.status == 200
    except Exception:
        return False


def decide(payload: dict, env) -> dict | None:
    after_tool = payload.get("hook_event_name") == "PostToolUse"
    if after_tool and payload.get("agent_id"):
        return None
    state = _state(env)
    if switched_off(env, state):
        return None
    if _headless(env.get("CLAUDE_CODE_ENTRYPOINT")):
        return None
    if after_tool and not managed_tmux(env):  # it can never be told, so do not scan or write per tool call
        return None
    sid, transcript = payload.get("session_id"), payload.get("transcript_path")
    if not isinstance(sid, str) or not SESSION_RE.match(sid) or not isinstance(transcript, str):
        return None
    folder = state / "budget"
    for d in (state, folder):  # the state folder holds the tokens and the log: owner only
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    # Parallel tool calls run this hook at the same time. One at a time reads and writes the state;
    # a tool call that finds it busy leaves the check to the one that holds it.
    with os.fdopen(os.open(folder / f"{sid}.lock", os.O_WRONLY | os.O_CREAT, 0o600), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if after_tool else 0))
        except BlockingIOError:
            return None
        return _check(payload, env, folder, sid, transcript, after_tool)


def _check(payload: dict, env, folder: Path, sid: str, transcript: str, after_tool: bool) -> dict | None:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from orion.dev_universe.control import budget
    from orion.dev_universe.control.handoff import HANDOFF_INSTRUCTION

    path = folder / f"{sid}.json"
    try:
        st = json.loads(path.read_text())
        if not isinstance(st, dict):
            st = {}
    except (OSError, ValueError):
        st = {}
    scan = budget.scan_transcript(transcript, st.get("scan"))
    st["scan"] = scan
    # Its handoff succeeded: keep counting (the handoff event's facts read this file), stop nudging.
    handed_off = (folder / f"{sid}.handed_off").exists()
    st["handed_off"] = handed_off
    out = None
    if _headless(scan.get("entrypoint")):
        st["skipped"] = "headless"
    else:
        if int(scan.get("blind_replies") or 0) >= budget.BLIND_REPLIES and not st.get("no_usage_logged"):
            # Claude keeps answering but no token count is read: the context check is blind, so say so once.
            st["no_usage_logged"] = True
            log_error(LookupError("no usage"), 0, env)
        seat = "prime" if env.get("ORION_DEV_UNIVERSE_SEAT") == "prime" else None
        # A prompt the control plane typed (a ping, a message, a first prompt) is not counted.
        # After a tool call the prompt is already in the transcript: none is pending.
        ev = budget.evaluate(scan, seat=seat, env=env,
                             pending_prompt=not after_tool and not budget.machine_typed(payload.get("prompt")))
        st["last"] = ev
        st["context_latched"] = bool(ev.get("context_latched"))
        if after_tool:
            due = ev["context_latched"] and budget.tool_nudge_due(ev["context_tokens"], st.get("nudge_tokens"))
        else:
            due = ev["over"] and budget.nudge_due(ev["prompts"], st.get("first_nudge_at"))
        if due and not handed_off and managed_tmux(env) and control_up(env):
            st.setdefault("first_nudge_at", ev["prompts"])
            st["nudges"] = int(st.get("nudges") or 0) + 1
            if ev["context_latched"]:
                st["nudge_tokens"] = ev["context_tokens"]
            note = (f"[Claude universe handoff] This session is past its handoff budget ({ev['reason']}). "
                    + HANDOFF_INSTRUCTION)
            out = {"hookSpecificOutput": {"hookEventName": "PostToolUse" if after_tool else "UserPromptSubmit",
                                          "additionalContext": note}}
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(st, fh)
    os.replace(tmp, path)
    return out


def _rotate(path: Path) -> None:
    """Past the limit, move the log to .log.1 (one old file is kept). One process at a time: the size
    is read under the lock, and a process that finds it busy just appends."""
    with os.fdopen(os.open(path.with_suffix(".lock"), os.O_WRONLY | os.O_CREAT, 0o600), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if path.exists() and path.stat().st_size > ERROR_LOG_LIMIT:
            os.replace(path, path.with_suffix(".log.1"))


def log_error(exc: Exception, size: int, env) -> None:
    """One line per failure, so a check that did not run leaves a trace. Never raises."""
    try:
        state = _state(env)
        path = state / "budget" / "hook_errors.log"
        if switched_off(env, state):
            return
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _rotate(path)
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cut = " (cut at the read limit)" if size >= STDIN_LIMIT else ""
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as fh:
            fh.write(f"{at} {type(exc).__name__} payload={size} chars{cut}\n")
    except Exception:
        pass


def main(stdin=None, env=None, stdout=None) -> int:
    env = os.environ if env is None else env
    raw = ""
    try:
        raw = (stdin or sys.stdin).read(STDIN_LIMIT)
        payload = json.loads(raw) if raw and raw.strip() else {}
        if not isinstance(payload, dict):
            return 0
        out = decide(payload, env)
        if out:
            (stdout or sys.stdout).write(json.dumps(out) + "\n")
    except Exception as exc:  # a hook must never break a prompt
        log_error(exc, len(raw), env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
