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

Two ways in, both for coding sessions only:

- as a Claude Code hook on Bash, for gh posts;
- as "--pre-push <remote> <url>" from git's own pre-push hook (scripts/git_hooks/pre-push), which knows exactly what is sent,
  whatever command started the push. It reads commit messages, authors, branch, tag and file names, and Markdown and text files
  for names, and commit messages for words from chat and memory. CI reads the other files (scripts/check_personal_terms.py).

Held as well: text this hook cannot read before the command runs, and any post or push while the database does not answer. A
command that is no GitHub write is never held.

Not seen: a post made by a script file, a program or a GitHub MCP tool; short or reworded private text; chat words in a pushed
file; what Juniper types to a coding session; and words she took back with "Forget this" (only Hub can answer that, and each
question uses up Orion's daily allowance).

Override, Juniper's call only: ORION_ALLOW_PUBLIC_TEXT=1 gh ... (or git push ...)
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
# Only as a prefix of the command itself (a "cd" may stand before it): text inside a post can name the variable too.
_OVERRIDE = re.compile(rf"\s*(?:cd\s+[^\s;&|]+\s*&&\s*)?{OVERRIDE}=1\s+gh\s")
_SECOND_CALL = re.compile(r"(?:[;&|]|\n)\s*(?:\w+=\S*\s+)*gh\s")
# What makes a call carry text. "gh pr ready $PR", or a printed line that names gh, carries none.
_CARRIES = re.compile(r"(?:\bgh(?:\.real)?\b|\bcurl\b).*?\s(?:-[A-Za-z]*[bFtcnfdT]|(?:--(?:body|title|comment|notes|subject|desc|description|field|raw-field"
                      r"|input|data|json|form|upload|fill|name|reason)[\w-]*)(?=[\s=@'\"]|$))|\bgh\s+(?:gist|release)\b", re.DOTALL)
_FILL = re.compile(r"\bgh\s+pr\s+create\b[^\n;|]*\s(?:--fill[\w-]*|-f)(?=\s|$)")
_GRAPHQL_READ = re.compile(r"\bgh\s+api\s+graphql\b(?!.*\bmutation\b).*\bquery=\s*['\"]?\s*(?:query\b|\{)", re.DOTALL)
RULE = "GitHub is public. "
MOST_RUNS = 60     # runs of eight words looked up on origin/main for one text


def git(cwd: Optional[str], *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd or None, capture_output=True, text=True, errors="replace", timeout=40)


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


def loaded(guard_loader: Optional[Callable[[], Any]] = None) -> Any:
    from orion.memory.mesh_edge import MeshEdgeUnavailable, load_guard

    guard = (guard_loader or load_guard)()
    if guard.chat is None or guard.chat_unread:
        raise MeshEdgeUnavailable(guard.chat_unread or "the chat words were not loaded")
    return guard


def decide(payload: Dict[str, Any], *, guard_loader: Optional[Callable[[], Any]] = None,
           public: Callable[[Sequence[str]], set[str]] = already_public) -> Optional[str]:
    """The refusal for this Bash call, or None."""
    from orion.fcc import mesh_edge_hook as edge
    from orion.memory.mesh_edge import MeshEdgeUnavailable
    from orion.privacy.public_text import load_hashes

    command = str((payload.get("tool_input") or {}).get("command") or "")
    if edge.push_skips_check(command):
        return f"is a push that skips the check (--no-verify or core.hooksPath). {RULE}Push without that"
    if not edge.is_github_write(command) or _GRAPHQL_READ.search(command) or not _CARRIES.search(command):
        return None
    waived = _OVERRIDE.match(command)
    if waived and not _SECOND_CALL.search(command, waived.end()):
        return None
    if _FILL.search(command):
        return f"takes its text from commit messages (--fill), which this check does not see. {RULE}Use --title and --body-file"
    if edge.hidden_body(command):
        return ("builds its text when it runs ($(...), backticks or a variable), so it cannot be read first. "
                f"{RULE}Write the text to a file in one command, then pass that file with --body-file <full path> in the next")
    parts = {"the command": command}
    files, unread = edge.body_files(command, payload.get("cwd") or None)
    for name, path in files:
        body = edge._read_whole(path)
        if body is None:
            unread.append(name)
        parts[name] = body or ""
    if unread:
        return (f"takes its text from {', '.join(unread[:5])}, which could not be read (missing, over 1 MB, piped in, or "
                f"changed by the same command). {RULE}Write the file in one command, then post it in the next")
    try:
        guard = loaded(guard_loader)
    except MeshEdgeUnavailable as exc:
        return f"could not be checked for private words ({exc}). {RULE}Try again when the database answers"
    return judge(parts, guard, load_hashes(), public)


def decide_push(remote: str, url: str, refs: Sequence[Sequence[str]], *, guard_loader: Optional[Callable[[], Any]] = None,
                public: Callable[[Sequence[str]], set[str]] = already_public) -> Optional[str]:
    """The refusal for what git is about to send, or None. Runs in the repo that pushes."""
    from orion.memory.mesh_edge import MeshEdgeUnavailable
    from orion.privacy import pre_push
    from orion.privacy.public_text import load_terms

    refs = [r for r in refs if len(r) == 4 and r[1].strip("0")]     # a delete publishes nothing
    if not refs or not pre_push.is_public(url):
        return None
    try:
        guard = loaded(guard_loader)
        hashes, allow = load_terms()
        found = pre_push.names_in_push(remote, refs, hashes=hashes, allow=allow, people=guard.names, url=url)
        if found:
            return (f"holds a private name or contact detail in {'; '.join(found[:8])}. {RULE}Say who it is without the name, and "
                    "change the commit that holds it: a later commit still publishes the old one")
        have = pre_push._public_refs(remote, url)
        messages = "\n".join(pre_push._git("log", "--encoding=UTF-8", "--format=%B", r[1], "--not", *have) for r in refs)
    except (MeshEdgeUnavailable, pre_push.Unreadable) as exc:
        return f"could not be checked for private words ({exc}). {RULE}Try again when the database answers"
    return judge({"a commit message": messages}, guard, hashes, public)


def _python_with_driver() -> Optional[str]:
    """The primary checkout's own Python, which has the Postgres driver. The system Python has none."""
    try:
        common = git(str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    path = Path(common).parent / ".venv" / "bin" / "python"
    return str(path) if common and path.exists() else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    push = args[:1] == ["--pre-push"]
    raw = sys.stdin.read()
    payload: Dict[str, Any] = {}
    if push:
        if os.environ.get(OVERRIDE) == "1" or not raw.strip():
            return 0
    else:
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
            return subprocess.run([other, "-B", __file__, *args], input=raw, text=True, env={**os.environ, CHILD: "1"}).returncode
    try:
        why = decide_push(*(args[1:] + ["", ""])[:2], [line.split() for line in raw.splitlines()]) if push else decide(payload)
    except Exception as exc:  # noqa: BLE001 -- held: only a GitHub write or a push gets far enough to raise
        why = f"could not be checked for private words ({type(exc).__name__}). {RULE}Tell Juniper that this check is broken"
    if not why:
        return 0
    print(f"{MARKER} Refused: this GitHub {'push' if push else 'post'} {why}. Override, Juniper's call only: {OVERRIDE}=1 in front "
          "of the command.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
