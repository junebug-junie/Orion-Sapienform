"""Private names in text that is about to be public (GitHub comments, issues, pull requests, pushes).

The repo is public. Two sources say which names are private:

- the hashed list in the repo, ``config/privacy/personal_terms.sha256`` (names, the home place, contact details);
- the people Orion knows, from the ``person`` table (``MeshEdgeGuard.names``). Juniper names people on camera
  cards all the time and nobody adds them to the hashed list by hand, so the list alone misses most of them.

What this does not see: a private fact written in new words with no name in it. The mesh-edge guard
(``orion/memory/mesh_edge.py``) sees one copied from memory; nothing sees one that is reworded.
"""
from __future__ import annotations

import re
import subprocess
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

from orion.privacy.personal_terms import (DENYLIST_REL, LINE_WITHHELD, REPLACEMENT, _h, line_hits, load_denylist,
                                          redact_terms)

# What a public copy shows in place of withheld words. It does not say why they are missing: a
# stranger must not learn that private memory or a private name stood there (Orion, PR #5354).
LEFT_OUT = "[not copied here]"
REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_TIMEOUT_SEC = 20.0
MAX_FILE_BYTES = 1_000_000
_NAME_WORD = re.compile(r"[^\W\d_]+")


class PushUnreadable(RuntimeError):
    """What a push would publish could not be read; the caller holds the push."""


def load_terms(root: Path | None = None) -> tuple[set[str], list[tuple[str, str]]]:
    """(hashes, allow) of the repo's list. Raises when it is missing or empty: a check with no list checks nothing."""
    hashes, allow = load_denylist((root or REPO_ROOT) / DENYLIST_REL)
    if not hashes:
        raise ValueError("the personal-terms list is empty")
    return hashes, allow


def load_hashes(root: Path | None = None) -> set[str]:
    return load_terms(root)[0]


def name_hashes(display_names: Iterable[str]) -> frozenset[str]:
    """Hashes of the words of each personal name. Only a label whose every word starts with a capital is a name:
    "Mail carrier" or "skeleton" is a description, and hiding the word "mail" everywhere would help nobody."""
    out: set[str] = set()
    for name in display_names:
        words = _NAME_WORD.findall(str(name or ""))
        if words and all(w[0].isupper() for w in words):
            out |= {h for w in words if len(w) > 2 for h in [_h(_fold(w))]}
    return frozenset(out)


def _fold(word: str) -> str:
    from orion.privacy.personal_terms import _ascii_fold

    return _ascii_fold(word).lower()


def leave_names_out(text: str, hashes: set[str]) -> tuple[str, int]:
    """(text with every private name replaced by ``LEFT_OUT``, how many lines held one)."""
    held = sum(1 for line in text.split("\n") if line_hits(line, hashes))
    if not held:
        return text, 0
    out = redact_terms(text, hashes)
    for mark in (LINE_WITHHELD, REPLACEMENT):
        out = out.replace(mark, LEFT_OUT)
    return out, held


def lines_with_names(text: str, hashes: set[str]) -> List[int]:
    return [n for n, line in enumerate(text.split("\n"), 1) if line_hits(line, hashes)]


# --- git push ------------------------------------------------------------------------------------


def _git(folder: str, *args: str) -> str:
    try:
        proc = subprocess.run(["git", "-c", "core.fsmonitor=", "-c", "core.quotePath=false", "-C", folder, *args],
                              capture_output=True, timeout=GIT_TIMEOUT_SEC, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PushUnreadable(type(exc).__name__) from exc
    if proc.returncode != 0:
        raise PushUnreadable(f"git {args[0]} exit {proc.returncode}")
    return proc.stdout.decode("utf-8", errors="replace")


def pushes_to_github(folder: str) -> bool:
    return "github.com" in _git(folder, "remote", "-v").lower()


def _added_lines(diff: str) -> Iterable[tuple[str, str]]:
    """(path, line) of every line a diff adds. Headers are only read outside hunks, so an added line that starts
    with "++ " is text, not a path."""
    path, left = "", 0
    for line in diff.split("\n"):
        if left > 0:
            if line.startswith("+"):
                left -= 1
                yield path, line[1:]
            continue
        if line.startswith("+++ "):
            path = line[4:].rstrip("\t").removeprefix("b/")
        elif line.startswith("@@ "):
            m = re.match(r"@@ -\S+ \+\d+(?:,(\d+))? @@", line)
            left = int(m.group(1)) if m and m.group(1) is not None else 1


def push_hits(folder: str, revs: Sequence[str], hashes: set[str], allow: Sequence[tuple[str, str]], *,
              uncommitted: bool = False) -> List[str]:
    """Where commits that no remote has yet hold a listed term: "commit <sha>" for a message, else a file path.
    ``uncommitted``: the same command also commits, so the working tree's changes count too. Same list and same
    ``allow`` lines as CI's gate on tracked files, which only sees them once they are already public."""
    found: dict[str, None] = {}

    def scan(diff: str) -> None:
        for path, line in _added_lines(diff):
            hits = line_hits(line, hashes)
            if any(not any(h == ah and fnmatch(path, g) for ah, g in allow) for h in hits):
                found[path] = None

    shas = _git(folder, "rev-list", *revs, "--not", "--remotes").split()
    for sha in shas:
        if line_hits(_git(folder, "show", "-s", "--format=%B", sha), hashes):
            found[f"commit {sha[:9]}"] = None
        scan(_git(folder, "show", "--format=", "-U0", "--no-color", "--no-ext-diff", "--no-textconv", sha))
    if uncommitted:
        top = _git(folder, "rev-parse", "--show-toplevel").strip()
        scan(_git(top, "diff", "HEAD", "-U0", "--no-color", "--no-ext-diff", "--no-textconv"))
        for rel in _git(top, "ls-files", "-z", "--others", "--exclude-standard").split("\0"):
            p = Path(top) / rel
            if rel and p.is_file() and not p.is_symlink():
                with p.open("rb") as fh:
                    text = fh.read(MAX_FILE_BYTES).decode("utf-8", errors="replace")
                hits = line_hits(text, hashes)
                if any(not any(h == ah and fnmatch(rel, g) for ah, g in allow) for h in hits):
                    found[rel] = None
    return list(found)


__all__ = ["LEFT_OUT", "PushUnreadable", "leave_names_out", "lines_with_names", "load_hashes", "load_terms",
           "name_hashes", "push_hits", "pushes_to_github"]
