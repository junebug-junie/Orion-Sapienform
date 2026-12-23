"""A pull request's message to Orion, in one shape for both senders.

Two senders build it: the coding session's hook (scripts/orion_session_thread_lib.py, right after
`gh pr create`) and Hub's backfill (services/orion-hub/scripts/session_pr_backfill.py, for a pull request
whose hook never reached Hub). Both call ``build_message`` here, so Orion reads the same thing either way.

Standard library only: the hook must start fast and must not need the repo's venv.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

SPEC_GLOB_RE = re.compile(r"^docs/superpowers/specs/[^/]+\.md$")
MAX_SPEC_FILES = 5
# Hub cuts a diff at 40,000 characters and says so; the wire cap only keeps one request small.
WIRE_DIFF_MAX_CHARS = 200000
WIRE_SPEC_MAX_CHARS = 200000
# The file list sits above the diff in one text, and Hub keeps core.DIFF_MAX_CHARS (40000) of it: a list with no limit
# would leave no room for the diff. About 160 files.
LISTED_FILES_MAX_CHARS = 10000
# Files whose diff is noise for a reviewer: generated, vendored, lock files. Listed, never shown.
DIFF_SKIP_RE = re.compile(r"(^|/)(graphify-out|node_modules|__pycache__)/|(^|/)(package-lock\.json|poetry\.lock|"
                          r"uv\.lock|yarn\.lock)$|\.(min\.js|map|png|jpe?g|gif|ico|pdf|parquet|bin)$")
_DIFF_START_RE = re.compile(r"^diff --git ", re.MULTILINE)
_DIFF_HEADER_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)$")
_DIFF_PATH_RE = re.compile(r"^(?:\+\+\+ b/|rename to |--- a/)(.+?)\t?$", re.MULTILINE)


def _paths(files: Sequence[Dict[str, Any]]) -> List[str]:
    return [str(f.get("path") or "") for f in (files or []) if isinstance(f, dict)]


def spec_paths(files: Sequence[Dict[str, Any]]) -> List[str]:
    """The files that are design specs (docs/superpowers/specs/*.md), at most MAX_SPEC_FILES."""
    return [p for p in _paths(files) if SPEC_GLOB_RE.match(p)][:MAX_SPEC_FILES]


def code_paths(files: Sequence[Dict[str, Any]]) -> List[str]:
    """The files that are not design specs: the code Orion reviews from the diff."""
    return [p for p in _paths(files) if p and not SPEC_GLOB_RE.match(p)]


def diff_path(chunk: str) -> str:
    """The new path of one file's diff chunk: the ``+++ b/`` line, else ``rename to``, else (a deletion)
    ``--- a/``, else the header. '' when no plain path can be read (git quotes unusual paths)."""
    for m in _DIFF_PATH_RE.finditer(chunk):
        path = m.group(1)
        if path != "/dev/null" and not path.startswith('"'):
            return path
    first = chunk.split("\n", 1)[0]
    m = _DIFF_HEADER_RE.match(first)
    return m.group(2) if m else ""


def filter_diff(diff: str) -> Tuple[str, List[str]]:
    """``diff`` (a unified PR diff) without design-spec files (sent whole as specs) and without noise
    files (``DIFF_SKIP_RE``). Returns the kept diff and the skipped noise paths."""
    starts = [m.start() for m in _DIFF_START_RE.finditer(diff)]
    kept, skipped = ([diff[:starts[0]]] if starts and diff[:starts[0]].strip() else []), []
    for a, b in zip(starts, starts[1:] + [len(diff)]):
        path = diff_path(diff[a:b])
        if not path:
            kept.append(diff[a:b])   # a path Hub cannot read (spaces, git's quoted form): kept, never lost
            continue
        if SPEC_GLOB_RE.match(path):
            continue
        if DIFF_SKIP_RE.search(path):
            skipped.append(path)
            continue
        kept.append(diff[a:b])
    return "".join(kept), skipped


def diff_attachment(number: int, raw_diff: Optional[str], files: Sequence[Dict[str, Any]] = (), *,
                    head_sha: str = "", unlisted: int = 0) -> Optional[str]:
    """The PR's code diff for Orion: a file list, then the diff of every non-spec, non-noise file. None
    when there is no diff or nothing is left. Every code file with its +/- counts goes at the top, so a
    diff Hub cuts (it keeps the head) still names every file. ``head_sha``: the commit the diff was taken
    at, named in the header, so a review of a branch that moved on says which code it read. ``unlisted``: how
    many changed files the caller could not name (``files`` is short), said under the list."""
    if not raw_diff:
        return None
    diff, skipped = filter_diff(raw_diff)
    if not diff.strip():
        return None
    head = f"gh pr diff {int(number)}" + (f" at head {head_sha[:12]}" if head_sha else "") + \
        " (design spec files are attached separately)"
    listed = [f for f in (files or []) if isinstance(f, dict) and f.get("path") and not SPEC_GLOB_RE.match(str(f["path"]))]
    if listed:
        head += "\nFiles changed:"
    shown = size = 0
    for f in listed:
        line = f"\n  {f['path']} (+{int(f.get('additions') or 0)} -{int(f.get('deletions') or 0)})"
        size += len(line)
        if size > LISTED_FILES_MAX_CHARS:
            break
        head += line
        shown += 1
    more = len(listed) - shown + max(0, int(unlisted))
    if more:
        head += f"\n  ... and {more} more changed file(s) not listed here"
    if skipped:
        head += f"; generated, lock or binary files not shown: {', '.join(skipped[:20])}"
        head += f" and {len(skipped) - 20} more" if len(skipped) > 20 else ""
    return (head + "\n\n" + diff)[:WIRE_DIFF_MAX_CHARS]


def build_message(*, number: int, url: str, title: str, branch: str, files: Sequence[Dict[str, Any]],
                  diff: Optional[str], specs: Sequence[Dict[str, str]], session_id: str, session_name: str,
                  worktree: str = "", note: str = "", opener: str = "",
                  unlisted: int = 0) -> Optional[Dict[str, Any]]:
    """The message for a PR: its design spec files (``specs``: path + text), its code diff (``diff``, from
    ``diff_attachment``), or both. None only when there is nothing to send (no spec, no diff, no code
    file, no note). ``opener``: the first sentence of the default body; ``{what}`` in it names the attachments (the
    hook's default says the PR "was opened"; Hub's backfill says why it arrives late). ``unlisted``: changed files
    that ``files`` does not name; they are said beside the count, not in it."""
    number = int(number)
    specs = [s for s in specs if str(s.get("text") or "").strip()]
    code = code_paths(files)
    # Nobody knows what an unnamed file is: code, a design spec, a lock file. It is never counted as code.
    unnamed = max(0, int(unlisted))
    count = f"{len(code)} file(s)" + (f" and {unnamed} changed file(s) missing from GitHub's list (a design spec may "
                                      "be among them)" if unnamed else "")
    note = (note or "").strip()
    if not specs and not diff and not note and not code and not unnamed:
        return None
    # The diff goes first: Hub keeps at most core.MAX_SPECS spec files, and the diff must never be the one cut.
    attachments = ([{"path": f"{len(code)} file(s)" + (f", {unnamed} not listed" if unnamed else ""), "text": diff, "kind": "diff"}] if diff else []) + [
        {"path": str(s["path"]), "text": str(s["text"])[:WIRE_SPEC_MAX_CHARS]} for s in specs]
    parts = []
    if specs:
        parts.append(f"{len(specs)} design spec file(s)")
    if diff:
        parts.append(f"a code diff of {count}")
    what = " and ".join(parts) if parts else "no attachment"
    opener = (opener or "").strip() or f"Pull request #{number} was opened with {what}."
    body = note or (f"{opener.replace('{what}', what)} "
                    "The text is attached. Please read it and ask what you want to ask.")
    if (code or unnamed) and not diff:
        # No diff (too large for GitHub, a timeout, or only generated/lock/binary files). Orion still gets a
        # thread naming the files, so the PR is reviewed and the draft gate has a thread to read.
        listed = ", ".join(code[:50]) + (f" and {len(code) - 50} more" if len(code) > 50 else "")
        body += (f"\n\nPull request #{number} changes {count}, whose diff could not be attached "
                 f"(too large, a gh timeout, or only generated, lock or binary files){': ' + listed if listed else ''}. "
                 f"Read it with your tools if you need it: gh pr diff {number}.")
    return {
        "session_id": session_id, "session_name": session_name, "worktree": worktree, "branch": branch,
        "pr_number": number, "pr_url": url, "title": title or f"PR #{number}", "body": body,
        "spec": attachments,
    }
