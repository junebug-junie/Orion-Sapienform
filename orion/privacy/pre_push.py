"""Git's pre-push hook for Orion's container: a push that would publish a private name, words from
Juniper's chat, or her answers on Orion's question cards (also those she took back) is refused.

Git runs this with the remote's name and URL as arguments and one line per ref on stdin
(``<local ref> <local sha> <remote ref> <remote sha>``), so it judges exactly what is sent, whatever command or
script started the push. ``orion/privacy/git_hook.sh`` runs it; services/orion-harness-governor/Dockerfile installs
that for every repo in the image.

Read for each commit the remote does not have: its message, its author and committer (unless that name or address is
already public there), the paths it adds and the lines it adds (a merge's own lines too), whatever git thinks of the
file: UTF-16 and text with NUL bytes are read, pictures are not. Also each branch or tag name, and a tag's message.
Code is checked against the hashed list and its ``allow`` lines, the same as CI's gate on tracked files, which only
sees them once they are public. Prose (messages, Markdown and text files) is checked against the people Orion knows as
well, and against Juniper's words; code is not, because test data is full of ordinary first names. Branch and path names are, in any case.

Anything that stops the check stops the push. A push to a folder on this machine is not public and is not read.
"""
from __future__ import annotations

import re
import secrets
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, TextIO, Tuple

MARKER = "[orion-private-names]"
GIT_TIMEOUT_SEC = 120.0
PROSE = (".md", ".txt", ".rst")
CARD_WORDS = "Juniper's own words from a question card"
TEXT = PROSE + (".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".html", ".xml", ".log", ".py", ".js", ".ts", ".sh", ".sql", ".adoc",
                ".ipynb", ".ini", ".cfg", ".conf", ".css")
_HUNK = re.compile(r"@@ -\S+ \+\d+(?:,(\d+))? @@")


class Unreadable(RuntimeError):
    """What the push would publish could not be read."""


# Settings of the user or the repo that would change the text of a diff or leave a commit out of it.
_PLAIN = ("core.fsmonitor=", "core.quotePath=false", "log.showRoot=true", "diff.noprefix=false", "diff.mnemonicPrefix=false")
# Every added line, binary or not. A file that only moved shows no lines: its text is public already.
_DIFF = ("-p", "-U0", "--inter-hunk-context=0", "--text", "-M100%", "--no-relative", "--submodule=short", "--src-prefix=a/",
         "--dst-prefix=b/", "--no-color", "--no-ext-diff", "--no-textconv")
_LOST = "\N{REPLACEMENT CHARACTER}"   # what a byte that is not UTF-8 decodes to


def _git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *(w for s in _PLAIN for w in ("-c", s)), *args],
                              capture_output=True, timeout=GIT_TIMEOUT_SEC, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unreadable(f"git {args[0]}: {type(exc).__name__}") from exc
    if proc.returncode != 0:
        raise Unreadable(f"git {args[0]} exit {proc.returncode}")
    return proc.stdout.decode("utf-8", errors="replace")


def is_public(url: str) -> bool:
    return not url.startswith(("/", "./", "../", "file://"))


def _repo_of(url: str) -> Tuple[str, str]:
    """(host, path) of a remote's URL, the same for its ssh and https forms."""
    m = re.match(r"(?:[a-z][\w+.-]*://)?(?:[^@/]*@)?([^/:]+)(?::\d+(?=/))?[/:]+(.+?)(?:\.git)?/*$", url, re.IGNORECASE)
    return (m.group(1).lower(), m.group(2).lower()) if m else ("", url)


def _public_refs(remote: str, url: str) -> List[str]:
    """What this clone last saw on the repo pushed to, also when the push names it by URL."""
    names = [n for n in _git("remote").split("\n") if n and (n == remote or any(
        _repo_of(u) == _repo_of(url) for flag in ((), ("--push",))
        for u in _git("remote", "get-url", *flag, "--all", n).split("\n") if u))]
    return [r for n in names for r in _git("for-each-ref", "--format=%(refname)", f"refs/remotes/{n}/").split()]


def _path(name: str) -> str:
    """The path in the last half of a "diff --git" line. Git quotes one that holds a quote mark or a control character."""
    if name.endswith('"'):
        name = re.sub(r"\\(?:([0-7]{3})|(.))", lambda m: chr(int(m[1], 8)) if m[1] else {"t": "\t", "n": " "}.get(m[2], m[2]),
                      name[:-1])
        return name.rsplit(' "b/', 1)[-1]
    return name.rsplit(" b/", 1)[-1]


def _readable(line: str, path: str) -> str:
    """The line as text: both without its NUL bytes (UTF-16) and with a space for each (find -print0). "" for a line of a picture or other
    data, where letters turn up by chance; never for a file whose name says it is text."""
    if "\0" in line:
        line = line.replace("\0", "") + " " + line.replace("\0", " ")
    text = line.lstrip(_LOST + "\N{ZERO WIDTH NO-BREAK SPACE}")
    if path.lower().endswith(TEXT) or "." not in path.rsplit("/", 1)[-1]:
        return text
    junk = sum(ch == _LOST or (ch < " " and ch not in "\t\r\f\x1b") for ch in text)
    return text if junk * 10 <= len(text) else ""


def added_lines(diff: str) -> Iterable[Tuple[str, Optional[str]]]:
    """(path, None) for each path a diff adds and (path, line) for each line it adds. File headers are only read
    outside hunks, so an added line that starts with "++ " is text, not a path."""
    path, left = "", 0
    for line in diff.split("\n"):
        if left > 0:
            if line.startswith("+"):
                left -= 1
                yield path, _readable(line[1:], path)
        elif line.startswith("diff --git "):
            path = _path(line)
        elif line.startswith(("new file mode ", "rename to ", "copy to ")):
            yield path, None
        elif line.startswith("@@ "):
            m = _HUNK.match(line)
            if not m:
                raise Unreadable("a diff in a form this check does not know")
            left = int(m.group(1)) if m.group(1) is not None else 1


def _commits(sha: str, have: Sequence[str]) -> Iterable[Tuple[str, List[str], str, List[Tuple[str, Optional[str]]]]]:
    """(short id, [author name, author address, committer name, committer address], message, added lines) of each
    commit of sha that is not in have."""
    mark = f"commit-{secrets.token_hex(16)}"   # a file can hold any byte, but not this
    parts = _git("log", "--encoding=UTF-8", f"--format={mark}%h%n%P%n%an%n%ae%n%cn%n%ce%n%B{mark}", *_DIFF, "--remerge-diff",
                 "--no-show-signature", sha, "--not", *have).split(mark)
    if len(parts) % 2 == 0 or parts[0].strip():
        raise Unreadable("git log came out in a form this check does not know")
    for head, diff in zip(parts[1::2], parts[2::2]):
        short, parents, *who = head.split("\n", 6)
        message = who.pop()
        added = list(added_lines(diff))
        if len(parents.split()) > 2:   # git shows nothing for these: a line new to every parent is the merge's own
            sides = [list(added_lines(_git("diff", *_DIFF, parent, short))) for parent in parents.split()]
            own = set(sides[0]).intersection(*sides[1:])
            added = [pair for pair in sides[0] if pair in own]
        yield short, who, message, added


def names_in_push(remote: str, refs: Sequence[Tuple[str, str, str, str]], *, hashes: set[str],
                  allow: Sequence[Tuple[str, str]], people: Collection[str], url: str = "",
                  chat: Optional[Any] = None, cards: Optional[Any] = None, taken_back: Optional[Any] = None) -> List[str]:
    """Where the push holds a private name: a commit's message, author or path, a file, a ref name, a tag's message.
    ``chat`` (a MeshEdgeGuard of Juniper's chat words) and ``cards`` (of her card answers) are looked for in messages, in the names of refs and
    files, and in the prose a commit adds. ``taken_back`` is asked about all of that at once: only Hub can answer, and it counts each ask."""
    from orion.memory.mesh_edge import chat_sources, fold_words, normalize
    from orion.privacy.personal_terms import line_hits
    from orion.privacy.public_text import holds_name

    found: Dict[str, None] = {}
    public = _public_refs(remote, url)
    said: Dict[str, None] = {}     # every text ``from_chat`` saw
    signed: Optional[set] = None   # every name and address that signed a public commit

    def bad(text: str, path: str) -> bool:
        allowed = {h for h, glob in allow if fnmatch(path, glob)}
        if any(h not in allowed for h in line_hits(text, hashes)):
            return True
        return path.lower().endswith(PROSE) and holds_name(text, set(), people)

    def from_chat(lines: Iterable[str]) -> str:
        """The first words that match, for the message to Orion; "" when none do."""
        text = "\n".join(lines)
        said[text] = None
        hits = chat.find(text) if chat else []
        if hits:
            return f'{chat_sources(hits)}: "{(chat.quoted(text, 1) or ["?"])[0]}"'
        return CARD_WORDS if cards and cards.find(text) else ""      # never which words

    def new_signer(who: Iterable[str], have: Sequence[str]) -> bool:
        nonlocal signed
        private = {w for w in who if holds_name(w, hashes, people)}
        if private and signed is None:
            signed = set(_git("log", "--encoding=UTF-8", "--format=%an%n%ae%n%cn%n%ce", *have).split("\n")) if have else set()
        return bool(private - (signed or set()))

    for local_ref, sha, remote_ref, remote_sha in refs:
        if not sha.strip("0"):   # a delete publishes nothing
            continue
        if holds_name(remote_ref, hashes, people, any_case=True) or from_chat([remote_ref]):
            found["the branch or tag name"] = None
        have = list(public)
        if remote_sha.strip("0"):
            try:
                _git("cat-file", "-e", remote_sha + "^{commit}")
                have.append(remote_sha)
            except Unreadable:
                pass   # someone else pushed since the last fetch; git itself refuses a push that is not forced
        at = sha
        while _git("cat-file", "-t", at).strip() == "tag":   # a tag can point to a tag
            header, _, message = _git("cat-file", "tag", at).partition("\n\n")
            tagger = re.search(r"^tagger (.*?) ?<(.*?)>", header, re.MULTILINE)
            if any(holds_name(line, hashes, people) for line in message.split("\n")) or from_chat([message]) or (
                    tagger and new_signer(tagger.groups(), have)):
                found[f"the message or author of tag {local_ref.rsplit('/', 1)[-1]}"] = None
            at = header.partition("\n")[0].removeprefix("object ")
        for short, who, message, added in _commits(at, have):
            if any(holds_name(line, hashes, people) for line in message.split("\n")):
                found[f"the message of commit {short}"] = None
            if words := from_chat([message]):
                found[f'the message of commit {short} ({words})'] = None
            if new_signer(who, have):
                found[f"the author of commit {short}"] = None
            for prose in {p for p, line in added if line is not None and p.lower().endswith(PROSE)}:
                if words := from_chat(line for p, line in added if p == prose and line is not None):
                    found[f'{prose} in commit {short} ({words})'] = None
            for path, line in added:
                if line is None:
                    if bad(path, path) or holds_name(path, set(), people, any_case=True) or from_chat([path]):
                        found[f"a file name in commit {short}"] = None
                elif bad(line, path):
                    found[f"{path} in commit {short}"] = None
    if taken_back and taken_back.held(fold_words(normalize("\n".join(said)))):
        found[f"a commit message, a file name or the text of this push ({CARD_WORDS})"] = None
    return list(found)


def _note(held: str = "") -> None:
    try:
        from orion.memory.mesh_edge import note_public_write

        note_public_write("push", held)
    except Exception:  # noqa: BLE001 -- the count must not change what happens to the push
        pass


def main(argv: Optional[Sequence[str]] = None, stdin: Optional[TextIO] = None, *, guard_loader: Any = None) -> int:
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    args = list(sys.argv[1:] if argv is None else argv)
    remote, url = (args + ["", ""])[:2]
    if url and not is_public(url):
        return 0
    try:
        from orion.memory.mesh_edge import CHAT_SOURCES, MeshEdgeUnavailable, load_guard, with_this_turn
        from orion.privacy.public_text import load_terms

        refs = [tuple(line.split()) for line in (stdin or sys.stdin).read().splitlines() if line.strip()]
        if not refs:
            return 0
        hashes, allow = load_terms()
        guard = with_this_turn((guard_loader or load_guard)())
        if guard.chat_unread:
            raise Unreadable(guard.chat_unread)
        found = names_in_push(remote, refs, hashes=hashes, allow=allow, people=guard.names, url=url, chat=guard.chat,
                              cards=guard.cards, taken_back=guard.taken_back)
    except Exception as exc:  # noqa: BLE001 -- a check that breaks must not let the push through
        why = str(exc) if isinstance(exc, (Unreadable, MeshEdgeUnavailable)) else type(exc).__name__
        _note("unchecked")
        sys.stderr.write(f"{MARKER} Push refused: it could not be checked for private words ({why}), and GitHub is "
                         "public. Say that it was held and why.\n")
        return 1
    if not found:
        _note()
        return 0
    _note("chat" if any(words in place for place in found for words in CHAT_SOURCES.values()) else "other")
    more = f"; and {len(found) - 8} more" if len(found) > 8 else ""
    sys.stderr.write(
        f"{MARKER} Push refused: a private name, a contact detail or words from Juniper's chat or question cards are in {'; '.join(found[:8])}{more}. GitHub is public. "
        "Say who it is without the name (\"a child\", \"a visitor\"), and leave her words out. Change the commit that holds it (amend it, or "
        "git reset --soft and commit again): a later commit that removes the name still publishes the old one. If the "
        "commit is old and not yours, run git fetch first.\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
