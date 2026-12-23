"""Git's pre-push hook for Orion's container: a push that would publish a private name is refused.

Git runs this with the remote's name and URL as arguments and one line per ref on stdin
(``<local ref> <local sha> <remote ref> <remote sha>``), so it judges exactly what is sent, whatever command or
script started the push. ``orion/privacy/git_hook.sh`` runs it; services/orion-harness-governor/Dockerfile installs
that for every repo in the image.

Read for each commit the remote does not have: its message, the paths it touches and the lines it adds (a merge's
own lines too). Also each branch or tag name, and a tag's message. Code is checked against the hashed list and its
``allow`` lines, the same as CI's gate on tracked files, which only sees them once they are public. Prose (messages,
ref names, Markdown and text files) is checked against the people Orion knows as well; code is not, because test
data is full of ordinary first names.

Anything that stops the check stops the push. A push to a folder on this machine is not public and is not read.
"""
from __future__ import annotations

import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, TextIO, Tuple

MARKER = "[orion-private-names]"
GIT_TIMEOUT_SEC = 120.0
PROSE = (".md", ".txt", ".rst")
_HUNK = re.compile(r"@@ -\S+ \+\d+(?:,(\d+))? @@")


class Unreadable(RuntimeError):
    """What the push would publish could not be read."""


def _git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", "-c", "core.fsmonitor=", "-c", "core.quotePath=false", *args],
                              capture_output=True, timeout=GIT_TIMEOUT_SEC, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unreadable(f"git {args[0]}: {type(exc).__name__}") from exc
    if proc.returncode != 0:
        raise Unreadable(f"git {args[0]} exit {proc.returncode}")
    return proc.stdout.decode("utf-8", errors="replace")


def is_public(url: str) -> bool:
    return not url.startswith(("/", "./", "../", "file://"))


def added_lines(diff: str) -> Iterable[Tuple[str, Optional[str]]]:
    """(path, None) for each file a diff touches and (path, line) for each line it adds. File headers are only read
    outside hunks, so an added line that starts with "++ " is text, not a path."""
    path, left = "", 0
    for line in diff.split("\n"):
        if left > 0:
            if line.startswith("+"):
                left -= 1
                yield path, line[1:]
        elif line.startswith("diff --git "):
            path = line.rsplit(" b/", 1)[-1]
            yield path, None
        elif line.startswith("@@ "):
            m = _HUNK.match(line)
            left = int(m.group(1)) if m and m.group(1) is not None else 1


def names_in_push(remote: str, refs: Sequence[Tuple[str, str, str, str]], *, hashes: set[str],
                  allow: Sequence[Tuple[str, str]], people: Collection[str]) -> List[str]:
    """Where the push holds a private name: a commit's message, a path in a commit, a ref name, a tag's message."""
    from orion.privacy.personal_terms import line_hits
    from orion.privacy.public_text import holds_name

    found: Dict[str, None] = {}
    known = _git("for-each-ref", "--format=%(refname)", f"refs/remotes/{remote}/").split() \
        if re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", remote) else []

    def bad(text: str, path: str) -> bool:
        allowed = {h for h, glob in allow if fnmatch(path, glob)}
        if any(h not in allowed for h in line_hits(text, hashes)):
            return True
        return path.lower().endswith(PROSE) and holds_name(text, set(), people)

    for local_ref, sha, remote_ref, remote_sha in refs:
        if not sha.strip("0"):   # a delete publishes nothing
            continue
        if holds_name(remote_ref, hashes, people):
            found["the branch or tag name"] = None
        if _git("cat-file", "-t", sha).strip() == "tag" and holds_name(
                _git("cat-file", "tag", sha).partition("\n\n")[2].replace("\n", " "), hashes, people):
            found[f"the message of tag {local_ref.rsplit('/', 1)[-1]}"] = None
        have = list(known)
        if remote_sha.strip("0"):
            try:
                _git("cat-file", "-e", remote_sha + "^{commit}")
                have.append(remote_sha)
            except Unreadable:
                pass   # someone else pushed since the last fetch; git itself refuses a push that is not forced
        # One NUL before each message and one after it: NUL is in no message, and in no text diff.
        log = _git("log", "--format=%x00%h%n%B%x00", "-p", "-U0", "--remerge-diff", "--no-renames", "--no-color",
                   "--no-ext-diff", "--no-textconv", "--no-show-signature", sha, "--not", *have).split("\0")
        for head, diff in zip(log[1::2], log[2::2]):
            short, _, message = head.partition("\n")
            if any(holds_name(line, hashes, people) for line in message.split("\n")):
                found[f"the message of commit {short}"] = None
            for path, line in added_lines(diff):
                if bad(path if line is None else line, path):
                    found[f"{'a file name' if line is None else path} in commit {short}"] = None
    return list(found)


def main(argv: Optional[Sequence[str]] = None, stdin: Optional[TextIO] = None, *, guard_loader: Any = None) -> int:
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    args = list(sys.argv[1:] if argv is None else argv)
    remote, url = (args + ["", ""])[:2]
    if url and not is_public(url):
        return 0
    try:
        from orion.memory.mesh_edge import load_guard
        from orion.privacy.public_text import load_terms

        refs = [tuple(line.split()) for line in (stdin or sys.stdin).read().splitlines() if line.strip()]
        if not refs:
            return 0
        hashes, allow = load_terms()
        found = names_in_push(remote, refs, hashes=hashes, allow=allow, people=(guard_loader or load_guard)().names)
    except Exception as exc:  # noqa: BLE001 -- a check that breaks must not let the push through
        why = str(exc) if isinstance(exc, Unreadable) else type(exc).__name__
        sys.stderr.write(f"{MARKER} Push refused: it could not be checked for private names ({why}), and GitHub is "
                         "public. Say that it was held and why.\n")
        return 1
    if not found:
        return 0
    more = f"; and {len(found) - 8} more" if len(found) > 8 else ""
    sys.stderr.write(
        f"{MARKER} Push refused: a private name or contact detail is in {'; '.join(found[:8])}{more}. GitHub is public. "
        "Say who it is without the name (\"a child\", \"a visitor\"). Change the commit that holds it (amend it, or "
        "git reset --soft and commit again): a later commit that removes the name still publishes the old one. If the "
        "commit is old and not yours, run git fetch first.\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
