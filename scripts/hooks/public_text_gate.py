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
  for names, commit messages for words from chat and memory, and the documents for words from chat. Documents and
  test files are read for words of Orion's letters, dreams, wants and wonder pages. CI reads the other files (scripts/check_personal_terms.py).

Held as well: text this hook cannot read before the command runs, and any post or push while the database does not answer. A
command that is no GitHub write is never held. A check that takes longer than DEADLINE refuses: Claude Code lets a command through when its
hook runs out of time.

Not seen: a post made by a script file, a program or a GitHub MCP tool; a repo that was told in an earlier command to skip its hooks; short or reworded private text; chat words in
pushed code; what Juniper types to a coding session; and words she took back with "Forget this" (only Hub can answer that, and each
question uses up Orion's daily allowance).

Override, Juniper's call only: ORION_ALLOW_PUBLIC_TEXT=1 gh ... (or git push ...). Each use is a line in LOG.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MARKER = "[orion-public-text]"
OVERRIDE = "ORION_ALLOW_PUBLIC_TEXT"
CHILD = "ORION_PUBLIC_TEXT_CHILD"
DSN_KEY = "ORION_MESH_EDGE_PG_DSN"
HOST_DB = "localhost:55432"      # where this host reaches the database that containers call by name
LOG = Path.home() / ".orion" / "public_text_gate.log"      # what went out unchecked; session start shows the last day
# Only as a prefix of the command itself (a "cd" may stand before it): text inside a post can name the variable too.
_OVERRIDE = re.compile(rf"\s*(?:cd\s+[^\s;&|]+\s*&&\s*)?{OVERRIDE}=1\s+gh\s")
# The words of a call that carry text: the value after one of these flags goes out.
_TEXT_FLAG = re.compile(r"-[A-Za-z]*[bFtcnfdTlm]|--(?:body|title|comment|notes|subject|desc|description|field|raw-field|input|data|json|form"
                        r"|upload|fill|name|reason|label|add-label|milestone|project|add-project|add-topic|homepage)(?:-[\w-]+)?(?==|$)")
# Here the plain words are the text: gh label create NAME.
_NAMED_GROUPS = frozenset({"gist", "release", "label", "repo", "project", "variable"})
_NAMELESS_VERBS = frozenset({"clone", "delete", "download", "sync", "set-default", "archive", "unarchive", "item-add", "link"})
_GRAPHQL_READ = re.compile(r"\S+\s+graphql\b(?!.*\bmutation\b).*\bquery=\s*['\"]?\s*(?:query\b|\{)", re.DOTALL)
_QUOTED = r"'[^']*'|\"(?:\\.|[^\"\\])*\""
_CLOSED = re.compile(rf"(?:[^'\"\\]|\\.|{_QUOTED})*", re.DOTALL)             # text whose quotes all close
_WORD = re.compile(rf"(?:[^\s'\"\\]|\\.|{_QUOTED})+", re.DOTALL)
_AS_WRITTEN = re.compile(rf"'[^']*'|\\.|(\"(?:\\.|[^\"\\])*\")", re.DOTALL)   # what the shell leaves alone; group 1 it does not
_PASSES_TEXT_ON = re.compile(r"\b(?:echo|printf|cat|tee)\b")
_BEFORE_GIT = re.compile(r"\b(?:rtk(?:\s+proxy)?|while|until)\s+")
FILES_LIST = Path("config") / "privacy" / "personal_terms_files.sha256"
RULE = "GitHub is public. "
DEADLINE = 100.0    # seconds; less than the hook's limit in .claude/settings.json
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
    return (repeats("Juniper's chat", guard.chat, text, public)
            or repeats("Orion's stored memories or Juniper's card answers", guard, text, public))


def repeats(whose: str, guard: Any, text: str, public: Callable[[Sequence[str]], set[str]], where: str = "") -> Optional[str]:
    """Why this text may not go out, when it repeats guarded words that are not public yet."""
    found = runs(guard, text)
    known = public(found) if found else set()
    left = [r for r in found if r not in known]
    if not left:
        return None
    shown = "; ".join('"' + " ".join(r.split()[:12]) + '"' for r in left[:3])
    return f"repeats words from {whose}{where}: {shown}. {RULE}Say it without those words, or leave it out"


class Call(NamedTuple):
    text: str        # from the word after gh, or from curl, to the end of the call
    start: int       # where it stands in the typed command; -1 in a heredoc
    nested: bool     # in quotes or in a heredoc: another shell may read it
    group: str
    verb: str


def _live(raw: str) -> str:
    """What the shell may still change in a text: single-quoted and escaped parts are out."""
    return re.sub(r"\\.", "", _AS_WRITTEN.sub(lambda m: m[1] or "", raw), flags=re.DOTALL)


def _expands(raw: str) -> bool:
    """The shell puts something else in this text: a variable, $(...) or backticks."""
    from orion.fcc.mesh_edge_hook import _HIDDEN_BODY

    return bool(_HIDDEN_BODY.search(_live(raw)))


def _words(call: str) -> List[tuple[str, str]]:
    """(word as typed, word without quote marks) of a call."""
    return [(w, re.sub(r"[\"'\\]", "", w)) for w in _WORD.findall(call)]


def _flags(call: Call) -> bool:
    return any(_TEXT_FLAG.match(plain) for _, plain in _words(call.text)) or not _CLOSED.fullmatch(call.text)


def text_calls(command: str) -> List[Call]:
    """The calls in this command that put text on GitHub. Reads, and writes that carry no text (gh pr ready 5), are left out."""
    from orion.fcc import mesh_edge_hook as edge

    stripped, bodies, _ = edge._strip_heredocs(command)
    found: List[Call] = []
    for text, typed in [(edge._unfold(stripped), True)] + [(edge._unfold(body), False) for body, _ in bodies]:
        only_words = edge._literal_regions(text) if typed else []       # echo "gh pr comment", grep "gh pr comment"
        spots = [(m.start(1), edge._call_end(text, m.start(1)), m) for m in edge._GH_CALL.finditer(text)]
        spots += [(start, end, None) for start, end in edge._curl_to_github(text)[0]]
        done = 0        # the end of the last call whose own words cannot run anything
        for start, end, m in sorted(spots, key=lambda spot: spot[0]):
            if start < done or any(a <= start <= b for a, b in only_words):
                continue
            nested = not typed or not _CLOSED.fullmatch(text[:start])
            group, verb = edge._gh_words(m, text) if m else ("curl", "")
            call = Call(text[start:end], start if typed else -1, nested, group, verb)
            if m and (group not in edge._GH_KNOWN_GROUPS or not edge.is_github_write("gh " + call.text) or group == "api" and _GRAPHQL_READ.match(call.text)):
                continue
            if not m and not (edge._CURL_WRITE.search(call.text) or "$" in call.text):
                continue
            if _flags(call) or verb in ("comment", "create", "new") or group in _NAMED_GROUPS and verb not in _NAMELESS_VERBS:
                found.append(call)
                if not nested and not edge._SUBSTITUTION.search(_live(call.text)):
                    done = end
    return found


def _fills(call: Call) -> bool:
    return call.group == "pr" and call.verb in ("create", "new") and any(re.match(r"--fill|-[dew]*f", plain) for _, plain in _words(call.text))


def _built_at_run_time(command: str, calls: Sequence[Call]) -> bool:
    """The shell makes some of the text that goes out. A pull request's number in a variable is fine: it is no text."""
    from orion.fcc import mesh_edge_hook as edge

    if not edge.hidden_body(command):
        return False
    if any(c.nested or "$'" in c.text or not _CLOSED.fullmatch(c.text) for c in calls):
        return True
    for call in calls:
        words = _words(call.text)
        every = call.group in _NAMED_GROUPS or not _flags(call)      # no flag in sight: a variable may hold it
        for at, (raw, _) in enumerate(words):
            is_text = every or _TEXT_FLAG.match(words[at][1]) or at and _TEXT_FLAG.match(words[at - 1][1])
            if _expands(raw) and (is_text or re.search(r"\[[@*]\]", raw)):
                return True
    # Text that another part of the command prints into a file or a pipe, or a heredoc that the shell fills in.
    stripped, bodies, _ = edge._strip_heredocs(command)
    ops = list(edge._HEREDOC_OP.finditer(stripped))
    if len(ops) != len(bodies) or any(not op.group(2) and edge._HIDDEN_BODY.search(body) for op, (body, _) in zip(ops, bodies)):
        return True
    text = edge._unfold(stripped)
    return any(_PASSES_TEXT_ON.search(part) and _expands(part) and (seg["sep"] in ("|", "|&", "(") or not edge._no_output_redirect(part))
               for seg in edge._segments(text) if not any(seg["start"] <= c.start < seg["end"] for c in calls)
               for part in [text[seg["start"]:seg["end"]]])


def _waived(command: str, calls: Sequence[Call]) -> bool:
    """Juniper's override stands in front of the one call that posts."""
    from orion.fcc.mesh_edge_hook import _strip_heredocs, _unfold

    m = _OVERRIDE.match(command)
    typed = [c for c in calls if c.start >= 0]
    if not m or len(typed) != 1 or any(kind != "data" for _, kind in _strip_heredocs(command)[1]):
        return False
    return not _unfold(_strip_heredocs(command)[0])[m.end():typed[0].start].strip()


def push_unchecked(command: str) -> bool:
    """A push typed so that git's hook, or this check in it, does not run."""
    from orion.fcc import mesh_edge_hook as edge

    if "push" not in command:
        return False
    if edge.push_skips_check(command) or edge.push_skips_check(_BEFORE_GIT.sub("", command)):
        return True
    text = _BEFORE_GIT.sub("", edge._unfold(edge._strip_heredocs(command)[0]))
    off = pushes = False
    for seg in edge._segments(text):
        parsed = edge._shell_words(text[seg["start"]:seg["end"]])
        words = list(parsed[0]) if parsed else []
        while words and (words[0] in edge._PREFIX_WORDS or edge._ASSIGNMENT.match(words[0]) or re.match(r"-|\d+[smhd]?$|CLAUDECODE$", words[0])):
            off = off or words[0].startswith("CLAUDECODE") or words[0] in ("-uCLAUDECODE", "--unset=CLAUDECODE")
            words.pop(0)
        if words[:1] in (["unset"], ["export"]):
            off = off or any(w.startswith("CLAUDECODE") for w in words[1:])
        if words[:1] == ["git"]:
            pushes = pushes or "push" in words[1:]
            at = next((k for k, w in enumerate(words) if w.lower() == "core.hookspath"), 0)
            off = off or "config" in words[:at] and (len(words) > at + 1 and "--get" not in words or any(w.startswith("--unset") for w in words))
    return off and pushes


def listed() -> tuple[set[str], list[tuple[str, str]]]:
    """(hashes, allow) of both lists of private words: the one Orion's posts are held to, and the one for files."""
    from orion.privacy.personal_terms import load_denylist
    from orion.privacy.public_text import load_terms

    hashes, allow = load_terms()
    more, more_allow = load_denylist(ROOT / FILES_LIST)
    return hashes | more, allow + more_allow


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

    command = str((payload.get("tool_input") or {}).get("command") or "")
    if push_unchecked(command):
        return f"is a push that skips the check (--no-verify, core.hooksPath or CLAUDECODE). {RULE}Push without that"
    calls = text_calls(command) if edge.is_github_write(command) else []
    if not calls:
        return None
    if _waived(command, calls):
        note("post waived", payload.get("cwd"))
        return None
    if any(map(_fills, calls)):
        return f"takes its text from commit messages (--fill), which this check does not see. {RULE}Use --title and --body-file"
    if _built_at_run_time(command, calls):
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
    return judge(parts, guard, listed()[0], public)


def _known_here(sha: str) -> List[str]:
    """The commit the remote branch stands on, when this clone has it. It is public already."""
    return [sha] if sha.strip("0") and git(None, "cat-file", "-e", sha + "^{commit}").returncode == 0 else []


def _is_test(path: str) -> bool:
    return any(part in ("tests", "test", "evals", "fixtures") for part in path.lower().split("/")[:-1]) or path.rsplit("/", 1)[-1].startswith("test_")


def decide_push(remote: str, url: str, refs: Sequence[Sequence[str]], *, guard_loader: Optional[Callable[[], Any]] = None,
                own_loader: Optional[Callable[[], Any]] = None, public: Callable[[Sequence[str]], set[str]] = already_public) -> Optional[str]:
    """The refusal for what git is about to send, or None. Runs in the repo that pushes."""
    from orion.memory.mesh_edge import MeshEdgeUnavailable, own_writing_guard
    from orion.privacy import pre_push

    refs = [r for r in refs if len(r) == 4 and r[1].strip("0")]     # a delete publishes nothing
    if not refs or not pre_push.is_public(url):
        return None
    try:
        guard = loaded(guard_loader)
        hashes, allow = listed()
        found = pre_push.names_in_push(remote, refs, hashes=hashes, allow=allow, people=guard.names, url=url)
        if found:
            return (f"holds a private name or contact detail in {'; '.join(found[:8])}. {RULE}Say who it is without the name, and "
                    "change the commit that holds it: a later commit still publishes the old one")
        have = pre_push._public_refs(remote, url)
        messages, documents, tests = [], {}, {}
        for r in refs:
            for short, _, message, added in pre_push._commits(r[1], [*have, *_known_here(r[3])]):
                messages.append(message)
                for path, line in added:
                    if line is not None and path.lower().endswith(pre_push.PROSE):
                        documents.setdefault((path, short), []).append(line)
                    elif line is not None and _is_test(path):
                        tests.setdefault((path, short), []).append(line)
        own = (own_loader or own_writing_guard)() if documents or tests else None
    except (MeshEdgeUnavailable, pre_push.Unreadable) as exc:
        return f"could not be checked for private words ({exc}). {RULE}Try again when the database answers"
    why = judge({"a commit message": "\n".join(messages)}, guard, hashes, public)
    for (path, short), lines in documents.items():
        why = why or repeats("Juniper's chat", guard.chat, "\n".join(lines), public, f" in {path}, commit {short}")
    for (path, short), lines in [*documents.items(), *tests.items()]:
        why = why or repeats("a letter, dream, want or page of Orion's", own, "\n".join(lines), public,
                             f" in {path}, commit {short} (a test needs made-up words)")
    return why


def _primary() -> Path:
    """The primary checkout: it has the Postgres driver and the live .env files, a worktree has neither."""
    try:
        common = git(str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        common = ""
    return Path(common).parent if common else ROOT


def _python_with_driver() -> Optional[str]:
    path = _primary() / ".venv" / "bin" / "python"
    return str(path) if path.exists() else None


def read_only_login() -> str:
    """The login Orion's own check reads with (orion_readonly), from the live .env, as this host reaches it. "" when there is none."""
    try:
        lines = (_primary() / "services" / "orion-harness-governor" / ".env").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    found = [line.split("=", 1)[1].strip().strip("\"'") for line in lines if line.startswith(DSN_KEY + "=")]
    return re.sub(r"@[^/@]+/", f"@{HOST_DB}/", found[-1]) if found else ""


def note(what: str, where: Optional[str] = None) -> None:
    """One line for something that went out unchecked. Never its text."""
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{what}\t{where or os.getcwd()}\n")
    except OSError as exc:
        print(f"{MARKER} this could not be written to {LOG}: {type(exc).__name__}", file=sys.stderr)


def _refuse(push: bool, why: str) -> int:
    print(f"{MARKER} Refused: this GitHub {'push' if push else 'post'} {why}. Override, Juniper's call only: {OVERRIDE}=1 in front "
          "of the command.", file=sys.stderr)
    return 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    push = args[:1] == ["--pre-push"]
    raw = sys.stdin.read()
    payload: Dict[str, Any] = {}
    if push:
        if not raw.strip():
            return 0
        if os.environ.get(OVERRIDE) == "1":
            note("push waived")
            return 0
    else:
        try:
            payload = json.loads(raw)
            command = str((payload.get("tool_input") or {}).get("command") or "")
        except (ValueError, AttributeError):
            return 0
        if payload.get("tool_name") != "Bash" or not re.search(r"\bgh\b|github|\bpush\b", command):
            return 0
    if not os.environ.get(DSN_KEY) and (login := read_only_login()):
        os.environ[DSN_KEY] = login
    if not os.environ.get(CHILD):       # the check runs in a process of its own, so that it can be stopped wherever it is
        try:
            import psycopg2  # noqa: F401
            python = sys.executable
        except ImportError:
            python = _python_with_driver() or sys.executable
        try:
            return subprocess.run([python, "-B", __file__, *args], input=raw, text=True, env={**os.environ, CHILD: "1"}, timeout=DEADLINE).returncode
        except subprocess.TimeoutExpired:
            return _refuse(push, f"could not be checked for private words within {DEADLINE:.0f} seconds. {RULE}Make the text shorter, or try again")
    try:
        why = decide_push(*(args[1:] + ["", ""])[:2], [line.split() for line in raw.splitlines()]) if push else decide(payload)
    except Exception as exc:  # noqa: BLE001 -- held: only a GitHub write or a push gets far enough to raise
        why = f"could not be checked for private words ({type(exc).__name__}). {RULE}Tell Juniper that this check is broken"
    return _refuse(push, why) if why else 0


if __name__ == "__main__":
    raise SystemExit(main())
