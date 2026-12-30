#!/usr/bin/env python3
"""PreToolUse hook: a coding session's GitHub post or push is refused when it holds private words.

The repo is public. Orion's own posts pass such a check (orion/fcc/mesh_edge_hook.py); coding sessions had none, and private
names, health and travel details reached pull requests, comments and commit messages (issue #6053). This hook reads the same
commands with the same parser and looks for the same things:

- a name or contact detail: the hashed list, and the people Orion knows (orion/privacy/public_text.py);
- eight words in a row, or a whole sentence, from Juniper's chat, her card answers or Orion's stored memories
  (orion/memory/mesh_edge.py).

One difference: words that already stand in a file on origin/main are let through. They are public, and most matches in real
posts were a database command that Juniper once pasted into chat.

For "git push" it reads the messages of the commits that no origin branch has. File contents are CI's job
(scripts/check_personal_terms.py).

Held as well: text this hook cannot read before the command runs, and any post while the database does not answer. A command
that is no GitHub write or push is never held.

Not seen: a post made by a script file or a program, short or reworded private text, what Juniper types to a coding session,
and words she took back with "Forget this" (only Hub can answer that, and each question uses up Orion's daily allowance).

Override, Juniper's call only: ORION_ALLOW_PUBLIC_TEXT=1 gh ...
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MARKER = "[orion-public-text]"
OVERRIDE = "ORION_ALLOW_PUBLIC_TEXT"
CHILD = "ORION_PUBLIC_TEXT_CHILD"
HOST_DSN = "postgresql://postgres:postgres@localhost:55432/conjourney"
_OVERRIDE = re.compile(rf"(?:^|[;&|\n]|\benv\s)\s*{OVERRIDE}=1\s")
_PUSH = re.compile(r"(?:^|[\s;&|(])git\b((?:\s+-C\s+\S+|\s+-c\s+\S+)*)\s+push\b")
_DRY = re.compile(r"\s(?:--dry-run|-n|--delete|-d)\b")
RULE = "GitHub is public. "
MOST_RUNS = 60     # runs of eight words looked up on origin/main for one text


def git(cwd: Optional[str], *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd or None, capture_output=True, text=True, errors="replace", timeout=40)


def push_messages(command: str, cwd: Optional[str]) -> Optional[str]:
    """The messages a "git push" in this command would publish, "" for none, None when they cannot be read."""
    out: List[str] = []
    for m in _PUSH.finditer(command):
        if _DRY.search(re.split(r"[;&|\n]", command[m.end():], maxsplit=1)[0]):
            continue
        at = re.findall(r"-C\s+(\S+)", m.group(1))
        cd = re.findall(r"(?:^|[;&|(\n])\s*cd\s+([^\s;&|]+)", command[:m.start()])
        where = (at or cd or [""])[-1].strip("'\"")
        folder = os.path.join(cwd or os.getcwd(), os.path.expanduser(where)) if where else cwd
        try:
            got = git(folder, "log", "HEAD", "--not", "--remotes=origin", "--format=%B")
        except (OSError, subprocess.SubprocessError):
            return None
        if got.returncode:
            return None
        out.append(got.stdout)
    return "\n".join(out)


def runs(guard: Any, text: str) -> List[str]:
    """Every guarded run of words, and every guarded sentence of eight words or fewer, that stands in the text."""
    from orion.memory.mesh_edge import fold_words, normalize

    folded = fold_words(normalize(text))
    hay = f" {' '.join(folded)} "
    found = {" ".join(folded[i:i + guard.shingle_n]): None for i, _ in guard._shingle_positions(folded)}
    found.update({p: None for p in guard.phrases if f" {p} " in hay and not any(r in p for r in found)})
    return list(found)


_FOLDS = {"a": "(a|an|the)", "that": "(that|which)"}


def already_public(found: Sequence[str]) -> set[str]:
    """Those runs that stand on one line of a file on origin/main."""
    if not found or len(found) > MOST_RUNS:   # so much copied text is not one shared command; and the search would be slow
        return set()
    patterns = {r: r"[^a-z0-9]+".join(_FOLDS.get(w, w) for w in r.split()) for r in found}
    args = [a for p in patterns.values() for a in ("-e", p)]
    try:
        got = git(str(ROOT), "grep", "-hiIE", *args, "origin/main", "--")
    except (OSError, subprocess.SubprocessError):
        return set()
    text = got.stdout
    return {r for r, p in patterns.items() if re.search(p, text, re.IGNORECASE)}


def judge(parts: Dict[str, str], guard: Any, hashes: set[str], public: Callable[[Sequence[str]], set[str]] = already_public) -> Optional[str]:
    """Why these texts may not go out, or None. Quotes at most twelve matched words, for the writer only."""
    from orion.privacy.public_text import lines_with_names, unescaped

    named = [f"{where} (line {', '.join(map(str, lines[:5]))})" for where, body in parts.items()
             if (lines := lines_with_names(unescaped(body), hashes, guard.names))]
    if named:
        return (f"holds a private name or contact detail in {'; '.join(named)}. {RULE}Say who it is without the name "
                "(\"a child\", \"a visitor\"), or put a bracket in its place. Juniper's first name is fine")
    text = "\n".join(parts.values())
    for whose, one in (("Juniper's chat", guard.chat), ("Orion's stored memories or Juniper's card answers", guard)):
        found = runs(one, text)
        known = public(found) if found else set()
        left = [r for r in found if r not in known]
        if left:
            shown = "; ".join('"' + " ".join(r.split()[:12]) + '"' for r in left[:3])
            return f"repeats words from {whose}: {shown}. {RULE}Say it without those words, or leave it out"
    return None


def decide(payload: Dict[str, Any], *, guard_loader: Optional[Callable[[], Any]] = None,
           public: Callable[[Sequence[str]], set[str]] = already_public) -> Optional[str]:
    """The refusal for this Bash call, or None."""
    from orion.fcc import mesh_edge_hook as edge

    command = str((payload.get("tool_input") or {}).get("command") or "")
    cwd = payload.get("cwd") or None
    write, push = edge.is_github_write(command), bool(_PUSH.search(command))
    if not (write or push) or _OVERRIDE.search(command):
        return None
    parts: Dict[str, str] = {}
    if write:
        if edge.hidden_body(command):
            return ("builds its text when it runs ($(...), backticks or a variable), so it cannot be read first. "
                    f"{RULE}Write the text to a file in one command, then pass that file with --body-file <full path> in the next")
        parts["the command"] = command
        files, unread = edge.body_files(command, cwd)
        for name, path in files:
            body = edge._read_whole(path)
            if body is None:
                unread.append(name)
            parts[name] = body or ""
        if unread:
            return (f"takes its text from {', '.join(unread[:5])}, which could not be read (missing, over 1 MB, piped in, or "
                    f"changed by the same command). {RULE}Write the file in one command, then post it in the next")
    if push:
        messages = push_messages(command, cwd)
        if messages is None:
            return f"publishes commits whose messages could not be read. {RULE}Run git push from inside the worktree"
        parts["a commit message"] = messages
    if not any(p.strip() for p in parts.values()):
        return None
    from orion.memory.mesh_edge import MeshEdgeUnavailable, load_guard
    from orion.privacy.public_text import load_hashes

    try:
        guard = (guard_loader or load_guard)()
        if guard.chat is None or guard.chat_unread:
            raise MeshEdgeUnavailable(guard.chat_unread or "the chat words were not loaded")
    except MeshEdgeUnavailable as exc:
        return f"could not be checked for private words ({exc}). {RULE}Try again when the database answers"
    return judge(parts, guard, load_hashes(), public)


def _python_with_driver() -> Optional[str]:
    """The primary checkout's own Python, which has the Postgres driver. The system Python has none."""
    try:
        common = git(str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    path = Path(common).parent / ".venv" / "bin" / "python"
    return str(path) if common and path.exists() else None


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
        command = str((payload.get("tool_input") or {}).get("command") or "")
    except (ValueError, AttributeError):
        return 0
    if payload.get("tool_name") != "Bash" or not re.search(r"\bgh\b|github|\bpush\b", command):
        return 0
    os.environ.setdefault("ORION_MESH_EDGE_PG_DSN", HOST_DSN)
    try:
        import psycopg2  # noqa: F401
    except ImportError:
        other = None if os.environ.get(CHILD) else _python_with_driver()
        if other:
            return subprocess.run([other, "-B", __file__], input=raw, text=True, env={**os.environ, CHILD: "1"}).returncode
    try:
        why = decide(payload)
    except Exception as exc:  # noqa: BLE001 -- only a GitHub write or push gets this far with a chance to raise
        why = f"could not be checked for private words ({type(exc).__name__}). {RULE}Tell Juniper that this check is broken"
    if not why:
        return 0
    print(f"{MARKER} Refused: this GitHub post or push {why}. Override, Juniper's call only: {OVERRIDE}=1 in front of the command.",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
