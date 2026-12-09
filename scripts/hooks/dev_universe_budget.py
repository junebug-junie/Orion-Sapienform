#!/usr/bin/env python3
"""Claude Code UserPromptSubmit hook: tell a long session to hand off to a fresh one.

It counts this session's typed prompts and context use (orion/dev_universe/control/budget.py).
Past budget, it adds a note to the turn: finish the current step, then run
`scripts/universe handoff new` and `scripts/universe handoff submit`. After the first note it repeats at most every second prompt.

It never blocks a prompt. Any error: no output, exit 0. It reads only the new part of the
transcript each time (the scan state is kept per session in
~/.orion/dev-universe/budget/<session>.json), so it stays fast on a large transcript.

Off switches: a headless run (claude -p, entrypoint sdk-*), ORION_DEV_UNIVERSE_HANDOFF=0,
or the file ~/.orion/dev-universe/handoff.off. The Prime seat (ORION_DEV_UNIVERSE_SEAT=prime)
gets its own budget (10 prompts) instead of the worker budgets.
ORION_DEV_UNIVERSE_STATE overrides the folder (tests).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
STDIN_LIMIT = 1 << 20


def _state(env) -> Path:
    raw = env.get("ORION_DEV_UNIVERSE_STATE")
    return Path(raw) if raw else Path.home() / ".orion" / "dev-universe"


def _headless(entrypoint) -> bool:
    return isinstance(entrypoint, str) and entrypoint.startswith("sdk")


def decide(payload: dict, env) -> dict | None:
    if str(env.get("ORION_DEV_UNIVERSE_HANDOFF", "")).strip() == "0":
        return None
    state = _state(env)
    if (state / "handoff.off").exists():
        return None
    if _headless(env.get("CLAUDE_CODE_ENTRYPOINT")):
        return None
    sid, transcript = payload.get("session_id"), payload.get("transcript_path")
    if not isinstance(sid, str) or not SESSION_RE.match(sid) or not isinstance(transcript, str):
        return None
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from orion.dev_universe.control import budget
    from orion.dev_universe.control.handoff import HANDOFF_INSTRUCTION

    folder = state / "budget"
    path = folder / f"{sid}.json"
    try:
        st = json.loads(path.read_text())
        if not isinstance(st, dict):
            st = {}
    except (OSError, ValueError):
        st = {}
    scan = budget.scan_transcript(transcript, st.get("scan"))
    st["scan"] = scan
    out = None
    if _headless(scan.get("entrypoint")):
        st["skipped"] = "headless"
    else:
        seat = "prime" if env.get("ORION_DEV_UNIVERSE_SEAT") == "prime" else None
        ev = budget.evaluate(scan, seat=seat, env=env)
        st["last"] = ev
        if ev["over"] and budget.nudge_due(ev["prompts"], st.get("first_nudge_at")):
            st.setdefault("first_nudge_at", ev["prompts"])
            st["nudges"] = int(st.get("nudges") or 0) + 1
            note = (f"[Claude universe handoff] This session is past its handoff budget ({ev['reason']}). "
                    + HANDOFF_INSTRUCTION)
            out = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": note}}
    for d in (state, folder):  # the state folder holds the tokens and the log: owner only
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(st, fh)
    os.replace(tmp, path)
    return out


def main(stdin=None, env=None, stdout=None) -> int:
    try:
        raw = (stdin or sys.stdin).read(STDIN_LIMIT)
        payload = json.loads(raw) if raw and raw.strip() else {}
        if not isinstance(payload, dict):
            return 0
        out = decide(payload, os.environ if env is None else env)
        if out:
            (stdout or sys.stdout).write(json.dumps(out) + "\n")
    except Exception:  # a hook must never break a prompt
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
