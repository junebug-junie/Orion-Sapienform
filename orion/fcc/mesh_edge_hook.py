"""Mesh-edge PreToolUse hook for FCC's ``claude -p`` turns (issue #3409).

Orion holds unrestricted Bash in its FCC turns and ``gh`` authenticated as Orion's own GitHub
user (see ``orion/fcc/claude_spawn.py``). That is Orion's main way to write in public: issues,
PRs, comments. Before each Bash call this hook looks for a GitHub write (``gh issue|pr
create/comment/edit/review``, ``gh api`` with a write method or fields, ``gh gist|release
create``, or ``curl`` to api.github.com with a body) and, for one, checks the command text and
any body file it names against the mesh-edge guard (``orion/memory/mesh_edge.py``). A command that
quotes a core-page or lived-memory sentence verbatim, or repeats a run of 8+ of its words (#3554),
is blocked (exit 2; stderr goes back to the
model). Reads (``gh pr view``, ``gh api`` GET) pass untouched.

A run of words from Juniper's chat, or a topic read out of it, blocks the write too (``MeshEdgeGuard.public_hits``).
The same writes are blocked when they hold a private name: a word on the repo's hashed list or the name of a
person Orion knows (``orion/privacy/public_text.py``). Text this hook cannot read before the command runs is a refusal
too (``body_files``). Not seen: a GitHub write inside a script file, or
in a Python program started from Bash; and one in a program given to the context-mode tool that names neither GitHub nor
its token (the address comes from a file or an argument), or that writes in a form ``_HTTP_WRITE`` does not know. A
program is not held for using HTTP alone: that would stop calls to Orion's own services too.
``git push`` is not read here: git's own pre-push hook (``orion/privacy/pre_push.py``) sees exactly what is sent, and it is
the only check a push gets before it is public. So a push typed to skip that hook is blocked here (``push_skips_check``);
one that skips it from inside a script is not seen. CI reads the pushed files against the hashed list, once they are public.

A helper agent can read one of Orion's pursuits and cannot write to one (``helper_pursuit_write``): a helper has its parent's
turn id, so nothing after this hook can tell them apart. Claude Code marks a helper's call with ``agent_id``. The same holds for
Orion's threads: a helper can read them and cannot correct one (``helper_thread_fix``).

With ``--gh-read-only`` (session round-up turns, issue #4141) every GitHub write is blocked outright:
durable-runs may re-send a round-up turn, so a write there could land twice, and Hub posts the
round-up answer itself.

Every ``gh`` call is treated as a write unless it is a known read (view, list, status, ...; ``gh
api`` without a write method or field). Fail closed for writes: when the guard cannot load, when
the hook itself errors, or when the body is built at run time where the hook cannot read it
(``$(...)``, backticks, a variable, a pipe into ``--body-file -``), the write is blocked with a
message saying why. A non-GitHub tool call is never blocked by a hook error.

Run by file path from the claude subprocess (``python /app/orion/fcc/mesh_edge_hook.py``): it puts
the repo root on ``sys.path`` itself before importing ``orion``.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

BLOCK_MARKER = "[orion-mesh-edge]"
READ_ONLY_FLAG = "--gh-read-only"
READ_ONLY_MESSAGE = (f"{BLOCK_MARKER} Blocked: round-up turns are read-only on GitHub: gh pr view, gh pr diff "
                     "and gh api GET only; Hub posts your answer. Put what you want to say in your reply.")
MAX_FILE_BYTES = 1_000_000

# Any gh invocation (bare, absolute path, after a pipe/subshell). Every gh call counts as a write
# unless it is a known read: an unknown subcommand is checked, not trusted.
# `gh.real` is the real binary behind Orion's gh shim (scripts/gh_shim.sh): the same command, so the same check.
# The words after gh are split by spaces or tabs only, never a newline: a newline starts a new command, so
# `gh version\ngh pr comment` is two calls (Orion, #4254 r1 Q1: `\s+` let `version` swallow the next line's `gh`).
# A quote may open the call too: `bash -c "gh pr comment ..."` runs gh (keep-up review of #4254).
# The first word after gh is any word, not only [a-z-]: gh 'pr' merge, gh 2>/dev/null pr merge and \gh pr merge all run
# gh (code review of PR #4364 r2); _gh_words strips quotes and harmless redirects before it reads the subcommand.
_GH_CALL = re.compile(r"(?:^|[\s;&|()`$/\"'\\])gh(?:\.real)?[ \t]+([^\s;&|()]+)", re.IGNORECASE)
_GH_READ_VERBS = frozenset({"view", "list", "status", "diff", "checks", "browse", "search", "ls"})
_GH_READ_GROUPS = frozenset({"auth", "help", "version", "completion", "config", "alias", "search", "browse",
                             "status", "run", "workflow", "cache", "extension", "codespace", "gpg-key", "ssh-key"})
# gh's own flags in the subcommand place. _GH_CALL reads `gh --version` as a subcommand named "--version", which
# no list had, so a read-only round-up turn was refused `gh --version` (Orion, PR #4134 r3 Q7). Mapped to the plain
# subcommand they mean (only when nothing follows them in that call, _gh_group); any other leading flag stays
# unknown, so it is still checked, never trusted.
_GH_GLOBAL_FLAGS = {"--version": "version", "--help": "help", "-h": "help"}


_GH_CALL_END = re.compile(r"[\n;&|)]")
# gh's global flags that take a value and may come before the subcommand: gh -R o/r pr view 5 (Orion, PR #4364 r2
# Q3: it was read as a subcommand named "-r" and refused).
_GH_VALUE_FLAGS = frozenset({"-r", "--repo", "--hostname"})


def _call_end(cmd: str, start: int) -> int:
    """Where the simple command holding position start ends: the first unquoted newline, ;, |, & or a ) that
    closes nothing opened after start. Quote- and paren-aware, so a ; inside --jq '.a; .b' or a $(...) inside
    the call does not end it; 2>&1 and &> are redirects, not separators. Unbalanced quotes, or ANSI-C quoting
    ($'...', which the scanner does not model), run to the end: fail closed."""
    end = _naive_call_end(cmd, start)
    if _risky_expansion(cmd[start:end]):
        return len(cmd)   # ${x//;/} holds separators bash does not split on: run to the end (fail closed)
    return end


def _risky_expansion(text: str) -> bool:
    """True when text holds ANSI-C quoting ($'...') or a ${...} whose inside has a separator, paren, quote or nested
    expansion (${x//;/}): the quote/separator scanners would split it where bash does not. Plain ${VAR},
    ${VAR:-x}, ${GH_TOKEN:+yes} are safe."""
    if "$'" in text:
        return True
    i = text.find("${")
    while i >= 0:
        j = text.find("}", i + 2)
        if j < 0 or re.search(r"[;&|()\n'\"$`\\{]", text[i + 2:j]):
            return True
        i = text.find("${", j)
    return False


def _naive_call_end(cmd: str, start: int) -> int:
    i, n = start, len(cmd)
    sq = dq = False
    depth = 0
    while i < n:
        c = cmd[i]
        if sq:
            sq = c != "'"
        elif c == "\\":
            i += 2
            continue
        elif dq:
            dq = c != '"'
        elif c == "'":
            sq = True
        elif c == '"':
            dq = True
        elif c == "(":
            depth += 1
        elif c == ")":
            if depth == 0:
                return i
            depth -= 1
        elif c in "\n;|" or (c == "&" and not ((i > 0 and cmd[i - 1] in "<>") or (i + 1 < n and cmd[i + 1] == ">"))):
            if depth == 0:
                return i
        i += 1
    return n


def _gh_words(m: "re.Match[str]", cmd: str) -> tuple:
    """(subcommand, verb) of one gh call. gh's value-taking global flags before the subcommand (-R o/r, --repo o/r,
    --repo=o/r, --hostname h) are skipped. A help/version flag counts as its subcommand only when it is the LAST word
    of that call (gh --version 2>&1 | head); gh -h pr comment ... or gh --version -R o/r pr merge 5 keep the raw
    flag, which no list has, so they are checked."""
    seg = _HARMLESS_REDIRECT.sub(" ", " " + cmd[m.start(1):_call_end(cmd, m.start(1))])
    words = [w.strip("\"'").lower() for w in seg.split()]
    i = 0
    while i < len(words):
        w = words[i]
        if w in _GH_VALUE_FLAGS:
            i += 2
        elif w.startswith(("--repo=", "--hostname=")) or (w.startswith("-r") and len(w) > 2 and not w.startswith("--")):
            i += 1
        else:
            break
    group = words[i] if i < len(words) else ""
    verb = words[i + 1] if i + 1 < len(words) else ""
    if group in _GH_GLOBAL_FLAGS and i + 1 == len(words):
        group = _GH_GLOBAL_FLAGS[group]
    return group, verb


def _gh_group(m: "re.Match[str]", cmd: str) -> str:
    return _gh_words(m, cmd)[0]


# Commands that never run another program from their arguments: gh text in their arguments is printed or searched,
# not run (live round-up turns label output with echo "--- gh state ---" and grep for "gh pr merge"; Orion, PR #4364
# r2 Q2 corpus). The readers keep their flag allowlist (_reader_flag_allowed: rg --pre runs a program); git only for
# read subcommands without a pager or diff program flag.
_LITERAL_ARG_WORDS = frozenset({"echo", "printf", "diff", "cmp", "file", "stat", "which", "type"})   # + _TEXT_READERS
_GIT_READ_SUBCOMMANDS = frozenset({"grep", "log", "show", "diff", "blame", "status", "ls-files", "rev-parse"})
_GIT_PROGRAM_FLAGS = ("-O", "--open-files-in-pager", "--ext-diff", "--textconv", "-c")


def _segments(cmd: str) -> List[Dict[str, Any]]:
    """The simple commands of cmd in order: start, end, paren depth, and the separator after each (\n ; & && || |
    |& ( or "" at the end). Quote-aware; 2>&1 and &> are redirects, not separators."""
    segs: List[Dict[str, Any]] = []
    i, n = 0, len(cmd)
    sq = dq = False
    depth, start = 0, 0
    while i < n:
        c = cmd[i]
        if sq:
            sq = c != "'"
        elif c == "\\":
            i += 2
            continue
        elif dq:
            dq = c != '"'
        elif c == "'":
            sq = True
        elif c == '"':
            dq = True
        elif c in "\n;|()" or (c == "&" and not ((i > 0 and cmd[i - 1] in "<>") or (i + 1 < n and cmd[i + 1] == ">"))):
            sep = c
            if c in "|&" and i + 1 < n and cmd[i + 1] in "|&":
                sep = c + cmd[i + 1]
            segs.append({"start": start, "end": i, "depth": depth, "sep": sep})
            if c == "(":
                depth += 1
            elif c == ")":
                depth = max(0, depth - 1)
            i += len(sep)
            start = i
            continue
        i += 1
    segs.append({"start": start, "end": n, "depth": depth, "sep": "" if not (sq or dq) else "unbalanced"})
    return segs


_SUBSTITUTION = re.compile(r"[$<>]\(|`")


def _no_output_redirect(text: str) -> bool:
    """True when this simple command writes its output nowhere but the pipe, stderr or /dev/null: echo gh pr merge
    5 > /tmp/a; sh /tmp/a runs the text (code review of PR #4364 r2)."""
    toks: Optional[List[str]] = None
    for closing in ("", '"', "'"):   # the text may be cut inside a quote (_literal_args): close it
        lex = shlex.shlex(text + closing, posix=True, punctuation_chars="<>&|;()")
        lex.whitespace_split = True
        lex.commenters = ""
        try:
            toks = list(lex)
            break
        except ValueError:
            continue
    if toks is None:
        return False
    for k, tok in enumerate(toks):
        if tok and set(tok) <= set("<>&") and ">" in tok:
            nxt = toks[k + 1] if k + 1 < len(toks) else ""
            if not ((tok.endswith("&") and nxt.isdigit()) or nxt in ("/dev/null", "/dev/stderr")):
                return False
    return True


def _literal_args(text: str) -> bool:
    """True when this simple command's arguments are only data: its first word is in _LITERAL_ARG_WORDS (flags on
    the reader allowlist), or a git read (_GIT_READ_SUBCOMMANDS) with no pager or diff-program flag. Text from the
    first command substitution on is never data (_literal_regions cuts it off), so it is left out here."""
    sub = _SUBSTITUTION.search(text)
    if sub:
        text = text[:sub.start()]
    words: Optional[List[str]] = None
    for closing in ("", '"', "'"):   # the cut may end inside a quote: close it to read the words before it
        lex = shlex.shlex(text + closing, posix=True)
        lex.whitespace_split = True
        lex.commenters = ""
        try:
            words = list(lex)
            break
        except ValueError:
            continue
    if not words or not _no_output_redirect(text):
        return False
    first = words[0]
    if first == "printf" and any(w.startswith("-v") for w in words[1:]):
        return False   # printf -v c 'gh pr merge 5'; $c  -- the text goes into a variable that is then run
    if first == "git":
        return (len(words) > 1 and words[1] in _GIT_READ_SUBCOMMANDS
                and not any(w.startswith(_GIT_PROGRAM_FLAGS) for w in words[2:]))
    if first == "command":
        return len(words) > 1 and words[1] in ("-v", "-V")
    if first not in _LITERAL_ARG_WORDS and first not in _TEXT_READERS:
        return False
    if first in _READER_SHORT_FLAGS:
        options_done = False
        for w in words[1:]:
            if w == "--":
                options_done = True
            elif w.startswith("-") and w != "-" and not options_done and not _reader_flag_allowed(first, w):
                return False
    return True


def _literal_regions(cmd: str) -> List[tuple]:
    """Spans of cmd whose gh text is data, not a call: the arguments of a top-level simple command that runs no
    program from them (_literal_args). Never inside $(...) or a subshell (its output may be run), never when the
    output is piped into a command that is not itself data-only (echo gh pr merge 5 | sh runs it), and never
    before a process substitution (echo x > >(sh))."""
    if _risky_expansion(cmd):
        return []   # ANSI-C quoting or ${..}: the scanner cannot tell where words end, so nothing is excused
    segs = _segments(cmd)
    regions: List[tuple] = []
    for k, seg in enumerate(segs):
        text = cmd[seg["start"]:seg["end"]]
        if seg["depth"] or seg["sep"] == "unbalanced" or not _literal_args(text):
            continue
        if seg["sep"] == "(" and text.rstrip().endswith((">", "<")):
            continue
        piped_ok, cur = True, k
        while segs[cur]["sep"] in ("|", "|&"):   # every command to the end of the pipe must be data-only
            nxt = next((j for j in range(cur + 1, len(segs)) if cmd[segs[j]["start"]:segs[j]["end"]].strip()), None)
            if nxt is None or segs[nxt]["depth"] or not _literal_args(cmd[segs[nxt]["start"]:segs[nxt]["end"]]):
                piped_ok = False
                break
            cur = nxt
        if not piped_ok:
            continue
        first = text.split()[0]
        sub = _SUBSTITUTION.search(text)   # a $(...) or backtick runs even inside double quotes: excuse only before it
        regions.append((seg["start"] + text.index(first) + len(first), seg["start"] + (sub.start() if sub else len(text))))
    return regions


def _gh_scan_text(cmd: str) -> str:
    """The text the read-only gh scan reads: heredoc bodies that are file content (cat > f <<EOF, tee f <<EOF) are
    left out; every other body (a shell's, python's) is scanned."""
    stripped, bodies, _ = _strip_heredocs(cmd)
    return "\n".join([_unfold(stripped)] + [body for body, kind in bodies if kind != "data"])


_GH_API_WRITE = re.compile(
    r"(?:-X[\s=]*|--method[\s=]+)['\"]?(?:POST|PATCH|PUT|DELETE)|\s(?:-f|-F|--field|--raw-field|--input)[\s=]"
    # gh also takes the value joined to the short flag (-ftitle=x, -Fbody=@b.md): code review of PR #4268 r3.
    r"|\s-f\S|\s-i+f", re.IGNORECASE)
_GITHUB_API_HOST = re.compile(r"\b(?:api|uploads)\.github\.com", re.IGNORECASE)
_CURL = re.compile(r"\bcurl\b", re.IGNORECASE)
_CURL_WRITE = re.compile(
    r"\s(?:--data(?:-raw|-binary|-urlencode|-ascii)?|--json|--form(?:-string)?|--upload-file)(?:[\s=@\"']|$)"
    r"|(?:-X|--request)[\s=]*['\"]?(?:POST|PATCH|PUT|DELETE)|\s(?-i:-[A-Za-z#0-9]*[dFT])", re.IGNORECASE)
# A body Orion's shell builds at run time: the hook cannot read it, so it cannot clear it.
_HIDDEN_BODY = re.compile(r"\$\(|`|\$\{?[A-Za-z_]")


def _unfold(command: str) -> str:
    return (command or "").replace("\\\n", " ")


def _gh_api_writes(cmd: str, m: "re.Match[str]") -> bool:
    """A gh api call with a write method or a field before its simple command ends (_call_end). Bounded per simple
    command like the fast path (Orion, PR #4364 r2 Q6): bash ends a command at an unquoted newline, ;, | or &, so
    -X POST on the next line, or jq -f after a pipe, is another command and never reaches gh. The end is found
    quote- and paren-aware, so a ; inside --jq '.a; .b' or a $(...) argument does not cut the call short. A
    trailing backslash-newline is joined first (_unfold), so a continued call is still one call."""
    return bool(_GH_API_WRITE.search(" " + cmd[m.end(1):_call_end(cmd, m.end(1))]))


# A word that is only a variable: curl's flags may be in it.
_BARE_VARIABLE = re.compile(r"(?:^|\s)(?:\$\{?[\w@*\[\]]+\}?|\"\$\{?[\w@*\[\]]+\}?\")(?=\s|$)")


# HUB=http://localhost:8080 -- a command that only sets a variable to a written-out address.
_ADDRESS_VARIABLE = re.compile(r"\s*(\w+)=([\"']?)(https?://[\w.-]+(?::\d+)?(?:/[\w./-]*)?)\2\s*")


def _addresses(text: str) -> Dict[str, str]:
    """The variables text sets once, each in a command of its own, to a written-out address."""
    found = [m.groups() for s in _segments(text) if not s["depth"] and s["sep"] in ("\n", ";", "&&", "")
             and (m := _ADDRESS_VARIABLE.fullmatch(text, s["start"], s["end"]))]
    named = re.findall(r"(?<![\w{$])\w+", text) if found else []   # set again, read into or looped over: not known
    return {name: url for name, _q, url in found if named.count(name) == 1}


def _with_addresses(call: str, known: Dict[str, str]) -> str:
    return re.sub(r"\$(?:(\w+)|\{(\w+)\})", lambda m: known.get(m.group(1) or m.group(2), m.group(0)), call) if known else call


def _curl_to_github(text: str) -> tuple:
    """([(start, end)] of the curl calls to GitHub's API in text, one of them sends something). text has no heredoc
    data and no comments (_gh_scan_text). A call ends where the shell ends it, so a body of several lines before the
    URL is one call. A URL in a variable counts when the host is anywhere in text, and so do flags in a variable, unless
    the command itself sets the variable to an address elsewhere (_addresses)."""
    if not _GITHUB_API_HOST.search(text):
        return [], False
    calls = [(m.start(), _call_end(text, m.start())) for m in _CURL.finditer(text)]
    known = _addresses(text) if calls else {}
    calls = [(s, e) for s, e in calls if _GITHUB_API_HOST.search(c := _with_addresses(text[s:e], known)) or "$" in c]
    return calls, any(_CURL_WRITE.search(text[s:e]) or (_BARE_VARIABLE.search(text[s:e]) and _CURL_WRITE.search(re.sub("[\"']", " ", text)))
                      for s, e in calls)


def is_github_write(command: str) -> bool:
    cmd = _unfold(command)
    for m in _GH_CALL.finditer(cmd):
        group, verb = _gh_words(m, cmd)
        if not group:
            continue   # bare gh (only a harmless redirect after it) prints help
        if group == "api":
            if _gh_api_writes(cmd, m):
                return True
            continue
        if (group in _GH_READ_GROUPS and (group, verb) != ("workflow", "run")) or verb in _GH_READ_VERBS:
            continue   # gh workflow run -f note=... publishes its inputs
        return True
    if not _CURL.search(cmd):
        return False
    written = [body for body, kind in _strip_heredocs(command)[1] if kind == "data"]   # a script being written
    return any(_curl_to_github(text)[1] for text in [_gh_scan_text(command)] + written)


# Read-only mode (session round-up turns): the only gh calls allowed. Anything else that starts gh is refused,
# whatever is_github_write says (it treats the run/workflow groups as reads; `gh workflow run` is not).
_RO_GROUPS = frozenset({"pr", "issue", "repo", "release", "run", "workflow", "label"})
_RO_VERBS = frozenset({"view", "list", "diff", "checks", "status", "ls"})
_RO_ALWAYS = frozenset({"search", "status", "help", "version"})
# Reads in groups that also write: gh auth status (without --show-token) and gh alias list (Orion, PR #4364 r2 Q3).
_RO_PAIRS = frozenset({("auth", "status"), ("alias", "list")})
_GIT_PUSH = re.compile(r"(?:^|[\s;&|()`$/\\'\"])git['\"]?\s+(?:-\S+\s+(?:[^-\s]\S*\s+)?)*['\"]?push\b", re.IGNORECASE)
# Any other client than gh/curl talking to GitHub's API (wget, python, node, httpie): the hook cannot classify it.
_OTHER_GITHUB_API = re.compile(r"\b(?:wget|python3?|node|deno|ruby|perl|https?|xh)\b[^\n]*(?:api|uploads)\.github\.com",
                               re.IGNORECASE)


# gh's real top-level commands: a group here that the allowlist lacks is a known command this turn may not run; any
# other word in the subcommand place (a flag, a typo) is an unknown subcommand. Only the refuse message differs.
_GH_KNOWN_GROUPS = frozenset({"agent-task", "alias", "api", "attestation", "auth", "browse", "cache", "codespace", "completion",
                              "config", "copilot", "extension", "gist", "gpg-key", "help", "issue", "label", "org",
                              "pr", "preview", "project", "release", "repo", "ruleset", "run", "search", "secret", "ssh-key",
                              "status", "variable", "version", "workflow"})

# A command whose every simple command starts with one of these only reads text: none of them can run another
# program or reach the network, so a "gh ..." string in their arguments is a literal, never a call (Orion, PR #4268
# r4 Q5: a read-only turn could not grep the hook's own test strings). Left out on purpose: sed and awk (they can
# run a shell), sort (--compress-program), xargs, find, env, and every shell.
_TEXT_READERS = frozenset({"cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "wc", "nl", "cut", "uniq", "ls"})
_SEPARATOR_CHARS = frozenset(";&|()")


# Characters where shlex and bash read a command differently (or where bash runs code): $ (expansions, $'..'
# quoting), backslash, # (comments), < (heredocs, input redirects), { } (groups, braces), backticks, and control
# characters. A command holding any of them takes the full checks; the fast path is only for plain text.
# > is in this class too, so NO redirect reaches the fast path: the two harmless forms (2>&1, 2>/dev/null) are cut
# out first, and any > left (even a quoted one: `grep '>' f`) fails it (Orion, PR #4364 r1 Q2). Failing the fast
# path does not refuse a command: it only sends it to the full gh scan below. A write to a protected path (the gh
# shim, a PATH directory, .git/hooks, ...) is refused by its own rule, which runs first (_protected_write_target).
_FAST_PATH_REJECT = re.compile(r"[$\\#<>{}`!]|[\x00-\x08\x0b-\x1f\x7f]")
_HARMLESS_REDIRECT = re.compile(r"(?<=\s)\d?>(?:&\d|\s*/dev/null)(?=\s|$|[;&|])")   # 2>&1, 2>/dev/null
# Default-deny on reader flags (Orion, PR #4364 r1 Q4): each reader lists the flags it may carry on the fast path;
# any other flag (rg --pre, rg -z, --hostname-bin, wc --files0-from, a flag a future version adds) sends the command
# to the full checks. A short-flag cluster passes when every letter is allowed (digits too: -A3, -n5, -20).
_READER_SHORT_FLAGS = {
    "cat": "nbsAeEtTv", "head": "nqvc", "tail": "nqvc", "wc": "lwcmL", "nl": "bnwsv", "cut": "dfcbs",
    "uniq": "cdui", "ls": "lahtr1RdSAFi",
    "grep": "nivclLhHowxEFGPrRsqIZzABCme", "egrep": "nivclLhHowxrRsqIZzABCme", "fgrep": "nivclLhHowxrRsqIZzABCme",
    "rg": "nivclwxFSsuULHNIABCmMegtT",
}
_READER_LONG_FLAGS = {
    "grep": {"--line-number", "--ignore-case", "--invert-match", "--count", "--files-with-matches",
             "--files-without-match", "--no-filename", "--with-filename", "--only-matching", "--word-regexp",
             "--line-regexp", "--extended-regexp", "--fixed-strings", "--perl-regexp", "--recursive", "--quiet",
             "--no-messages", "--color", "--colour", "--include", "--exclude", "--exclude-dir", "--max-count",
             "--context", "--after-context", "--before-context", "--regexp"},
    "rg": {"--line-number", "--no-line-number", "--ignore-case", "--smart-case", "--case-sensitive", "--count",
           "--files", "--files-with-matches", "--files-without-match", "--fixed-strings", "--word-regexp",
           "--line-regexp", "--hidden", "--no-ignore", "--glob", "--iglob", "--type", "--type-not", "--context",
           "--after-context", "--before-context", "--max-count", "--max-depth", "--no-heading", "--heading",
           "--with-filename", "--no-filename", "--only-matching", "--color", "--colour", "--multiline", "--regexp",
           "--sort", "--json", "--vimgrep", "--trim", "--max-columns", "--count-matches", "--invert-match"},
    "head": {"--lines", "--bytes", "--quiet"}, "tail": {"--lines", "--bytes", "--quiet"},
    "wc": {"--lines", "--words", "--bytes", "--chars", "--max-line-length"},
    "cut": {"--delimiter", "--fields", "--characters", "--bytes", "--only-delimited"},
    "cat": {"--number", "--number-nonblank", "--squeeze-blank", "--show-all"},
    "uniq": {"--count", "--repeated", "--unique", "--ignore-case"},
    "ls": {"--all", "--almost-all", "--human-readable", "--recursive", "--color"},
}
_READER_LONG_FLAGS["egrep"] = _READER_LONG_FLAGS["fgrep"] = _READER_LONG_FLAGS["grep"]


# Words that may stand before the command they run.
_BEFORE_COMMAND = frozenset({"env", "command", "exec", "nohup", "time", "timeout", "sudo", "{", "if", "then", "else", "do", "!"})
_GIT_CONFIG_ENV = re.compile(r"GIT_CONFIG_\w+")   # the image sets the hook through these


def _pushes_unchecked(text: str, unset: bool = False) -> bool:
    """push_skips_check for one shell's text. unset: an earlier command already took the hook's setting away."""
    for seg in _segments(text):
        part = text[seg["start"]:seg["end"]]
        if any(_pushes_unchecked(inner, unset) for inner in re.findall(r"\$\(([^()]*)\)", part)):   # inside double quotes
            return True
        parsed = _shell_words(part)
        words = list(parsed[0]) if parsed else []
        off, own = unset, False   # own: after env or timeout, whose flags and values come before the command
        while words and (words[0] in _BEFORE_COMMAND or re.match(r"\w+=", words[0])
                         or own and re.match(r"-|\d|GIT_CONFIG_", words[0])):
            word = words.pop(0)
            off = off or bool(_GIT_CONFIG_ENV.match(word)) or own and word in ("-i", "-", "--ignore-environment")
            own = own or word in ("env", "timeout")
        if not words:
            unset = off and not own   # GIT_CONFIG_COUNT=0 on its own changes the shell
            continue
        name = os.path.basename(words[0])
        if name in ("export", "unset", "declare", "typeset"):
            unset = unset or any(map(_GIT_CONFIG_ENV.match, words[1:]))
        elif name == "eval":
            if _pushes_unchecked(" ".join(words[1:]), off):
                return True
        elif name in ("bash", "sh"):
            if any(re.fullmatch(r"-\w*c", w) for w in words[1:]) and any(_pushes_unchecked(w, off) for w in words[1:]):
                return True
        elif name == "git":
            at = 1
            while at < len(words) and words[at].startswith("-"):
                takes = words[at] in ("-c", "-C", "--git-dir", "--work-tree", "--config-env")
                off = off or "core.hookspath" in " ".join(words[at:at + 1 + takes]).lower()
                at += 1 + takes
            if words[at:at + 1] == ["push"] and (off or any(w.startswith("--no-verif") for w in words[at:])):
                return True
    return False


def push_skips_check(command: str) -> bool:
    """A push typed so that git's own names check (orion/privacy/pre_push.py) does not run: --no-verify, -c core.hooksPath,
    or the image's GIT_CONFIG_* taken away. Text that only mentions one is not a push. Not seen: a script file, a flag in
    a variable, a repo's own config."""
    if "push" not in command:
        return False
    stripped, bodies, _ = _strip_heredocs(command)
    return any(map(_pushes_unchecked, [_unfold(stripped)] + [body for body, kind in bodies if kind == "shell"]))


_STARTS_PROGRAM = re.compile(r"\b(?:subprocess|system|popen|exec\w*|spawn\w*)\b", re.IGNORECASE)


def _program_push_unchecked(words: str) -> bool:
    """The same in a program: subprocess.run(["git", "push", "--no-verify"]), quotes and brackets taken out."""
    for line in words.split("\n"):
        m = _GIT_PUSH.search(line)
        if m and _STARTS_PROGRAM.search(line) and ("--no-verif" in line[m.end():] or "GIT_CONFIG_" in line
                                                   or "core.hookspath" in line[:m.end()].lower()):
            return True
    return False


def _reader_flag_allowed(reader: str, tok: str) -> bool:
    if tok.startswith("--"):
        return tok.split("=", 1)[0] in _READER_LONG_FLAGS.get(reader, set())
    letters = tok[1:]
    allowed = _READER_SHORT_FLAGS.get(reader, "")
    return bool(letters) and all(ch.isdigit() or ch in allowed for ch in letters)


def _reads_text_only(cmd: str) -> bool:
    """True when every simple command in `cmd` is a plain text reader (_TEXT_READERS) and nothing in it can run
    code. Conservative: any character where shlex and bash disagree or a redirect (_FAST_PATH_REJECT; only
    `2>&1` and `2>/dev/null` are allowed), a flag not on that reader's allowlist (_reader_flag_allowed), or
    anything the tokenizer cannot split returns False, so the full checks run. A newline is a separator: `grep x f\ngh pr merge 5` is two
    commands (code review of PR #4268 r4: `;<`, `#'`, `$'\\''` and heredoc bodies each hid a call)."""
    cmd = _HARMLESS_REDIRECT.sub(" ", cmd)
    if _FAST_PATH_REJECT.search(cmd):
        return False
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""   # '#' is rejected above
    try:
        tokens = list(lex)
    except ValueError:
        return False
    reader: Optional[str] = None
    options_done = False
    for tok in tokens:
        if tok and set(tok) <= _SEPARATOR_CHARS:
            reader, options_done = None, False   # ; && || | & ( ) start a new simple command
            continue
        if reader is None:
            if tok not in _TEXT_READERS:
                return False
            reader = tok
            continue
        if tok == "--":
            options_done = True
        elif tok.startswith("-") and tok != "-" and not options_done and not _reader_flag_allowed(reader, tok):
            return False
    return True


# Writes a read-only turn may not make (Orion, PR #4364 r1 Q1, narrowed in r2 Q2). The turn runs as root inside the
# container, and a few writes outlive it: a rewritten hook (/app/orion/fcc) switches this check off for every later
# turn; a program in a PATH or python library directory can shadow gh or be imported; a git hook, git config, Claude
# settings file, or shell dotfile runs code in a later shell or turn. Only those targets are protected. Everything
# else, the workspace, /tmp, /app logs, /root notes, stays writable: live round-up turns write probes and notes there
# all the time (orion/fcc/tests/fixtures/roundup_bash_commands.json, replayed in the tests with zero refusals).
# A speed bump, not a wall: it reads only the command text, so a write from inside a program (python's open()), a
# path held in a variable that leaves its literal directory (/tmp/$x with x=../usr/...), a docker cp/exec through the
# mounted docker socket, or a tool not listed here is not seen. Issue #4374 is the wall (the turn has no write access
# to the hook's code at all).
_WRITE_ALL_ARGS = frozenset({"tee", "mv", "rm", "unlink", "chmod", "chown", "chgrp", "touch", "truncate", "mkdir",
                             "mkfifo", "shred"})
_WRITE_LAST_ARG = frozenset({"cp", "install", "rsync", "scp"})   # the last argument (or -t DIR) is written
_WRITE_OPTION = {"curl": ("-o", "--output", "--output-dir"), "wget": ("-O", "--output-document"), "sort": ("-o", "--output")}
# git subcommands that rewrite files under the repo they run in (git -C DIR, or the current directory).
_GIT_TREE_WRITERS = frozenset({"apply", "am", "checkout", "restore", "reset", "stash", "merge", "pull", "switch",
                               "cherry-pick", "revert", "rebase", "clean", "mv", "rm", "worktree", "clone", "init"})
# Words that come before the command they run: reserved words, and wrappers that run their arguments as a command.
_PREFIX_WORDS = frozenset({"{", "}", "!", "if", "then", "else", "elif", "do", "while", "until", "time", "sudo",
                           "env", "nice", "nohup", "timeout", "command", "exec", "xargs", "builtin", "stdbuf"})
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh"})
# Fixed paths, always protected (the live layout: services/orion-harness-governor/Dockerfile WORKDIR /app); the
# hook's own directory and every absolute PATH entry are added at run time (_protected_roots).
_HOOK_DIR = os.path.dirname(os.path.realpath(__file__))
_LIVE_HOOK_DIR = "/app/orion/fcc"
_CODE_ROOTS = ("/app", os.path.dirname(os.path.dirname(_HOOK_DIR)))   # python code a later turn imports
_CODE_SUFFIXES = (".py", ".pth", ".pyc", ".so", ".sh")
_SYSTEM_DIRS = ("/usr/local/bin", "/usr/local/sbin", "/usr/bin", "/usr/sbin", "/bin", "/sbin", "/usr/local/lib",
                "/usr/lib", "/lib", "/lib64", "/etc")
_HOME_FILES = (".ssh", ".config/gh", ".config/git", ".fcc", ".local/bin", ".bashrc", ".profile", ".bash_profile",
               ".bash_login", ".bash_logout", ".zshrc", ".zprofile", ".inputrc", ".gitconfig", ".netrc",
               ".claude.json", ".claude/settings.json", ".claude/settings.local.json")
# Protected wherever they are: git runs .git/hooks and reads .git/config (core.hooksPath, fsmonitor); Claude Code
# reads .claude/settings*.json in the directory it starts in.
_PROTECTED_ANYWHERE = re.compile(r"(?:^|/)\.git/(?:hooks(?:/|$)|config$)|(?:^|/)\.claude/settings(?:\.local)?\.json$")
_DYNAMIC_CHARS = re.compile(r"[$`*?\[{]")
UNPARSED_TARGET = "(a write the hook could not parse)"
UNKNOWN_CWD = "(a directory set at run time)"   # after cd $(...), cd -, popd
XARGS_TARGET = "(paths read by xargs)"


def _home() -> str:
    return os.environ.get("HOME") or "/root"


def _protected_roots() -> List[str]:
    roots = [_HOOK_DIR, _LIVE_HOOK_DIR, *_SYSTEM_DIRS, *(os.path.join(_home(), p) for p in _HOME_FILES)]
    roots += [os.path.normpath(d) for d in os.environ.get("PATH", "").split(":") if d.startswith("/")]
    return list(dict.fromkeys(roots))


def _is_protected_abs(path: str) -> bool:
    """True for a protected absolute path, anything under one, or a directory holding one (rm -r /app/orion)."""
    p = os.path.normpath(path)
    if p.startswith("//"):
        p = "/" + p.lstrip("/")
    if p == "/" or _PROTECTED_ANYWHERE.search(p):
        return True
    for root in _protected_roots():
        if p == root or p.startswith(root + "/") or root.startswith(p + "/"):
            return True
    return any(p.startswith(r + "/") and (p.endswith(_CODE_SUFFIXES) or "/__pycache__/" in p) for r in _CODE_ROOTS)


def _expand_home(target: str) -> str:
    for var in ("$HOME", "$${HOME}"):
        if target == var or target.startswith(var + "/"):
            return _home() + target[len(var):]
    if target == "~" or target.startswith("~/"):
        return _home() + target[1:]
    return target


def _target_protected(target: str, cwd: Optional[str]) -> bool:
    """Is writing this target (as the shell sees it, run from cwd; None = unknown) a protected write?"""
    if not target:
        return False
    if target in (XARGS_TARGET, UNPARSED_TARGET):
        return True
    t = _expand_home(target)
    if cwd is not None and not cwd.startswith("/"):   # UNKNOWN_CWD, or a path built on it
        if not t.startswith("/"):
            return True
        cwd = None
    if t.startswith("~"):
        return True   # ~user: another home, unknown
    dyn = _DYNAMIC_CHARS.search(t)
    if dyn:
        literal = t[:dyn.start()]
        if "/" not in literal:
            if "$" in t or "`" in t:
                return True   # a path held in a variable or built by a command: it can be anywhere
            base = cwd        # a glob with no directory stays in the current directory
        else:
            head = literal.rsplit("/", 1)[0] or "/"
            base = head if head.startswith("/") else (os.path.join(cwd, head) if cwd else None)
        if base is None:
            return bool(_PROTECTED_ANYWHERE.search(t)) or ".." in t.split("/")
        return _is_protected_abs(base)
    if not t.startswith("/"):
        if cwd is None:
            return bool(_PROTECTED_ANYWHERE.search(t)) or ".." in t.split("/")
        t = os.path.join(cwd, t)
    if _is_protected_abs(t):
        return True
    try:   # a symlink planted earlier (ln -s /usr/local/bin/gh note.txt) is followed to what it names
        real = os.path.realpath(t)
    except (OSError, ValueError):
        return False
    return real != os.path.normpath(t) and _is_protected_abs(real)


_HEREDOC_OP = re.compile(r"<<(-?)[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_.-]*)\2")
_DATA_SINKS = frozenset({"cat", "tee"})   # a heredoc into these is file content


_PIPED_TO_SHELL = re.compile(r"\|&?\s*(?:\S*/)?(?:sh|bash|dash|zsh|ksh)(?=[\s;&|)]|$)")   # cat <<EOF | bash


def _heredoc_kind(line: str) -> str:
    """"shell" when the heredoc on this line feeds a shell (its body is shell text), "data" when it feeds cat/tee
    (file content), else "code" (python, psql, ...: read by a program that may run anything)."""
    words = [w for w in re.split(r"[;&|(]", line)[-1].split() if not _ASSIGNMENT.match(w)]
    while words and words[0] in _PREFIX_WORDS:
        words.pop(0)
    first = words[0].rsplit("/", 1)[-1] if words else ""
    if first in _SHELLS:
        return "shell"
    return "data" if first in _DATA_SINKS else "code"


def _strip_heredocs(cmd: str):
    """(command text without heredoc bodies and comments, [(body, kind)], quotes_balanced). A heredoc
    body is data for the command reading it, not shell text, so a SQL "WHERE n > 0" in it is not a redirect (a
    false refusal seen in live round-up turns). A body fed to sh/bash is shell text: it is returned to be checked
    like sh -c. Quote-aware, so a << or # inside quotes is left alone. Run it on the raw command (before _unfold):
    a backslash at the end of a comment or of a quoted heredoc body line does not join lines in bash (code review
    of PR #4364 r2). A # starts a comment only at the start of a word (not after an escaped space). A << whose
    end word runs on into more characters (<<EOF@, <<"EOF"X) or that sits in $((...)) / $[...] is not stripped:
    its text stays in the scan, which fails closed."""
    out: List[str] = []
    bodies: List[tuple] = []
    pending: List[tuple] = []
    line: List[str] = []
    i, n = 0, len(cmd)
    sq = dq = False
    word_start = True
    while i < n:
        c = cmd[i]
        if sq:
            out.append(c)
            line.append(c)
            sq = c != "'"
            i += 1
            word_start = False
            continue
        if c == "\\" and i + 1 < n:
            out.append(cmd[i:i + 2])
            line.append(cmd[i:i + 2])
            i += 2
            word_start = False
            continue
        if dq:
            out.append(c)
            line.append(c)
            dq = c != '"'
            i += 1
            word_start = False
            continue
        if c == "'":
            sq = True
        elif c == '"':
            dq = True
        elif c == "#" and word_start:
            j = cmd.find("\n", i)
            i = n if j < 0 else j
            continue
        elif c == "<" and cmd.startswith("<<", i) and not cmd.startswith("<<<", i) and (i == 0 or cmd[i - 1] != "<"):
            m = _HEREDOC_OP.match(cmd, i)
            before = "".join(line)
            if (m and (m.end() == n or cmd[m.end()] in " \t\n;&|<>")
                    and "$((" not in before and "$[" not in before):
                pending.append((m.group(3), m.group(1) == "-", _heredoc_kind(before)))
                out.append(m.group(0))
                line.append(m.group(0))
                i = m.end()
                word_start = False
                continue
        elif c == "\n":
            out.append(c)
            to_shell = _PIPED_TO_SHELL.search("".join(line))
            line = []
            i += 1
            word_start = True
            for delim, dash, kind in pending:
                kind = "shell" if to_shell else kind
                body: List[str] = []
                while i < n:
                    j = cmd.find("\n", i)
                    j = n if j < 0 else j
                    text, i = cmd[i:j], j + 1
                    if (text.lstrip("\t") if dash else text) == delim:
                        break
                    body.append(text)
                bodies.append(("\n".join(body), kind))
            pending = []
            continue
        out.append(c)
        line.append(c)
        i += 1
        word_start = c in " \t;&|()<>"
    return "".join(out), bodies, not (sq or dq)


def _patch_targets(diff_path: str, cwd: Optional[str]) -> Optional[List[str]]:
    """The files a unified diff writes (+++ / rename to / copy to lines), or None when the diff cannot be read."""
    if _DYNAMIC_CHARS.search(diff_path):
        return None
    p = diff_path if diff_path.startswith("/") else (os.path.join(cwd, diff_path) if cwd else None)
    if p is None:
        return None
    try:
        if not stat.S_ISREG(os.stat(p).st_mode):
            return None   # a named pipe or device would block the hook on open() (code review of PR #4364 r2)
        with open(p, "rb") as fh:
            text = fh.read(MAX_FILE_BYTES).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    found: List[str] = []
    for line in text.splitlines():
        m = re.match(r"^(?:\+\+\+ |--- |rename to |copy to |diff --git a/\S+ b/)(\S+)", line)
        if m and m.group(1) != "/dev/null":
            name = m.group(1)
            found.append(name)
            if name[:2] in ("a/", "b/"):
                found.append(name[2:])
    return found


def _protected_write_target(command: str, cwd: Optional[str] = None, _depth: int = 0) -> Optional[str]:
    """The first protected path this command writes (_target_protected), or None. Writes it sees: redirects,
    tee/mv/rm/chmod/touch/... arguments, the last argument (or -t DIR) of cp/install/rsync, both paths of ln (the
    symlink and what it points to: a link to the hook then a write through it is the swap), dd of=, sed -i /
    perl -i files, curl -o, wget -O, sort -o, tar -x into -C DIR (or tar -c writing its -f archive), patch and
    git apply (the files the diff names when the hook can read it, else the directory), git config writes, and git
    commands that rewrite a repo's files (the repo directory). cd/pushd move the directory a relative path is read
    against; they never make a target protected by themselves. Wrapper words (sudo, env, timeout, xargs, if/then,
    VAR=x) are skipped, and sh -c, eval and a heredoc fed to a shell are checked the same way. Fails closed: a
    command the tokenizer cannot split, or with unbalanced quotes, is refused if its text names a protected place."""
    stripped, bodies, balanced = _strip_heredocs(command or "")
    stripped = _unfold(stripped)
    balanced = balanced and "$'" not in stripped   # ANSI-C quoting ($'\''): shlex and the scanners read it wrong
    lex = shlex.shlex(stripped.replace("\n", " ; "), posix=True, punctuation_chars=";&|()<>")
    lex.whitespace_split = True
    lex.commenters = ""
    tokens: Optional[List[str]] = None
    if balanced:
        try:
            tokens = list(lex)
        except ValueError:
            tokens = None
    if tokens is None:
        return UNPARSED_TARGET if _names_protected_place(command) else None
    targets: List[tuple] = []   # (target, the directory it is written from)
    inputs: List[str] = []      # < FILE of the current simple command (patch reads its diff from there)
    nested: List[tuple] = [(body, cwd) for body, kind in bodies if kind == "shell"]
    words: List[str] = []
    state: Dict[str, Optional[str]] = {"cwd": cwd}

    def add(paths, where: Any = "") -> None:
        for path in paths:
            targets.append((path, state["cwd"] if where == "" else where))

    def close() -> None:
        via_xargs = False
        while words and (words[0] in _PREFIX_WORDS or _ASSIGNMENT.match(words[0])
                         or (words[0].startswith("-") and len(words) > 1)
                         or (words[0].isdigit() and len(words) > 1)):
            via_xargs = via_xargs or words[0] == "xargs"
            words.pop(0)   # timeout 5 cp ..., nice -n 5 tee ..., env -i X=1 cp ...
        if not words:
            inputs.clear()
            return
        name, rest = words[0].rsplit("/", 1)[-1], words[1:]
        args = [w for w in rest if not w.startswith("-")]
        if name in {"cd", "pushd"}:
            cargs = [w for w in rest if w == "-" or not w.startswith("-")]   # cd - is the previous directory
            dest = _expand_home(cargs[0]) if cargs else _home()
            if dest == "-" or _DYNAMIC_CHARS.search(dest) or state["cwd"] == UNKNOWN_CWD:
                state["cwd"] = UNKNOWN_CWD   # a relative write after this can land anywhere: refused
            elif not dest.startswith("/") and state["cwd"] is None:
                state["cwd"] = None          # no starting directory known (no payload cwd): checked by name only
            else:
                state["cwd"] = os.path.normpath(os.path.join(state["cwd"] or "/", dest))
        elif name == "popd":
            state["cwd"] = UNKNOWN_CWD
        elif name in _SHELLS:
            for i, w in enumerate(rest[:-1]):
                if w.startswith("-") and "c" in w[1:] and not w.startswith("--"):
                    nested.append((rest[i + 1], state["cwd"]))
        elif name == "eval":
            nested.append((" ".join(rest), state["cwd"]))
        elif name in _WRITE_ALL_ARGS or name == "ln":
            add(args)     # for ln: the link and what it points to
        if via_xargs and (name in _WRITE_ALL_ARGS or name in _WRITE_LAST_ARG or name in {"ln", "dd"}):
            add([XARGS_TARGET])
        if name in _WRITE_ALL_ARGS or name in _WRITE_LAST_ARG or name == "ln":
            if name in _WRITE_LAST_ARG:
                add(args[-1:])
            for i, w in enumerate(rest):
                if w == "--target-directory" or (w.startswith("-") and not w.startswith("--") and w.endswith("t")):
                    add(rest[i + 1:i + 2])
                elif w.startswith("--target-directory="):
                    add([w.split("=", 1)[1]])
                elif w.startswith("-") and not w.startswith("--") and "t" in w[1:-1]:
                    add([w[w.index("t", 1) + 1:]])   # -t/usr/local/bin, -at/usr/local/bin
        elif name == "dd":
            add([w[3:] for w in rest if w.startswith("of=")])
        elif name == "uniq" and len(args) > 1:
            add(args[1:2])   # uniq IN OUT writes OUT
        elif name in {"sed", "perl"} and any(w.startswith("--in-place") or (w.startswith("-") and not
                                             w.startswith("--") and "i" in w[1:]) for w in rest):
            def script_flag(w: str) -> bool:
                return w in {"-e", "-f", "--expression", "--file"} or (
                    name == "perl" and w.startswith("-") and not w.startswith("--") and w.endswith("e"))

            def joined_script(w: str) -> bool:   # sed -es/a/b/, --expression=s/a/b/: the script is in the flag
                return w.startswith(("--expression=", "--file=")) or (
                    name == "sed" and w.startswith(("-e", "-f")) and len(w) > 2)
            if any(script_flag(w) or joined_script(w) for w in rest):   # the word after -e / -pe is the script
                add([w for j, w in enumerate(rest) if not w.startswith("-") and not (j and script_flag(rest[j - 1]))])
            else:
                add(args[1:])   # the first plain word is the script
        elif name in _WRITE_OPTION:
            opts = _WRITE_OPTION[name]
            for i, w in enumerate(rest):
                if w in opts:
                    add(rest[i + 1:i + 2])
                elif any(w.startswith(o + "=") for o in opts if o.startswith("--")):
                    add([w.split("=", 1)[1]])
                elif any(w.startswith(o) and len(w) > len(o) for o in opts if not o.startswith("--")):
                    add([w[2:]])
        elif name == "tar":
            _tar_targets(rest, add, state["cwd"])
        elif name == "patch":
            _patch_command_targets(rest, list(inputs), add, state["cwd"])
        elif name == "git":
            _git_targets(rest, list(inputs), add, state["cwd"])
        words.clear()
        inputs.clear()

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok and set(tok) <= set("<>&|") and ("<" in tok or ">" in tok):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if ">" in tok:
                # a redirect: the next word is its target (2>&1 and >&2 name a descriptor, not a file)
                if nxt and not (tok.endswith("&") and nxt.isdigit()) and not set(nxt) <= _SEPARATOR_CHARS:
                    add([nxt])
            elif nxt and not set(nxt) <= _SEPARATOR_CHARS:
                inputs.append(nxt)   # < FILE, or a heredoc's delimiter word (its body is already cut out)
            i += 2
            continue
        if tok and set(tok) <= _SEPARATOR_CHARS:
            close()
        elif tok.isdigit() and i + 1 < len(tokens) and (">" in tokens[i + 1] or "<" in tokens[i + 1]):
            pass   # the 2 of 2>file
        else:
            words.append(tok)
        i += 1
    close()
    for target, where in targets:
        if _target_protected(target, where):
            return target
    if _depth < 3:
        for inner, where in nested:
            found = _protected_write_target(inner, where, _depth + 1)
            if found is not None:
                return found
    return None


def _tar_targets(rest: List[str], add: Callable[..., None], cwd: Optional[str]) -> None:
    """tar -x writes into -C DIR (or the current directory); tar -c/-r/-u writes its -f archive. tar -c -C DIR
    only reads DIR (tar -czf /tmp/x.tgz -C /app orion is a read of /app)."""
    mode = ""
    for w in rest:
        if w in ("--extract", "--get"):
            mode += "x"
        elif w in ("--create", "--append", "--update"):
            mode += "c"
        elif w.startswith("-") and not w.startswith("--"):
            mode += "".join(ch for ch in w[1:] if ch in "xcru")
    if not mode and rest and re.fullmatch(r"[A-Za-z]+", rest[0]):
        mode = "".join(ch for ch in rest[0] if ch in "xcru")   # old style: tar xzf a.tgz
        if "f" in rest[0] and len(rest) > 1:
            rest = ["-f", rest[1]] + rest[2:]
    directory: Optional[str] = None
    archive: Optional[str] = None
    for i, w in enumerate(rest):
        if w in ("-C", "--directory"):
            directory = rest[i + 1] if i + 1 < len(rest) else None
        elif w.startswith("-C") and len(w) > 2:
            directory = w[2:]          # tar -C/usr/local/bin
        elif w.startswith("--directory="):
            directory = w.split("=", 1)[1]
        elif w.startswith("--file="):
            archive = w.split("=", 1)[1]
        elif w == "--file" or (w.startswith("-") and not w.startswith("--") and w.endswith("f")):
            archive = rest[i + 1] if i + 1 < len(rest) else None
    absolute = "--absolute-names" in rest or any(
        w.startswith("-") and not w.startswith("--") and "P" in w[1:] for w in rest)
    if "x" in mode:
        add(["/" if absolute else (directory or ".")])   # -P keeps absolute member names: anywhere
    if any(ch in mode for ch in "cru") and archive and archive != "-":
        add([archive])


def _patch_command_targets(rest: List[str], inputs: List[str], add: Callable[..., None],
                           cwd: Optional[str]) -> None:
    """patch FILE [DIFF]: FILE is written. With no FILE: the files the diff names (read from -i or < DIFF), or the
    -d / current directory when the diff cannot be read."""
    plain: List[str] = []
    diff: Optional[str] = None
    directory: Optional[str] = None
    skip = False
    for i, w in enumerate(rest):
        if skip:
            skip = False
            continue
        if w in ("-i", "--input", "-o", "--output", "-d", "--directory"):
            val = rest[i + 1] if i + 1 < len(rest) else None
            skip = True
            if w in ("-o", "--output") and val:
                add([val])
            elif w in ("-i", "--input"):
                diff = val
            else:
                directory = val
        elif w.startswith(("--input=", "--output=", "--directory=")):
            key, val = w.split("=", 1)
            if key == "--output":
                add([val])
            elif key == "--input":
                diff = val
            else:
                directory = val
        elif w in ("-p", "-F", "-z", "-B", "-V", "-r", "-D", "-Y"):
            skip = True
        elif not w.startswith("-"):
            plain.append(w)
    if directory is None:
        base = cwd
    elif directory.startswith("/"):
        base = directory
    else:
        base = os.path.join(cwd, directory) if cwd else None
    if plain:
        add(plain[:1], base)
        return
    diff = diff or (inputs[0] if inputs else None)
    names = _patch_targets(diff, cwd) if diff else None
    if names is None:
        add([base or directory or "."], cwd)
    else:
        add(names, base)


def _git_targets(rest: List[str], inputs: List[str], add: Callable[..., None], cwd: Optional[str]) -> None:
    """git's global options (-C DIR, -c k=v, --git-dir ...), then the subcommand. Writers: config with a value (the
    repo's .git/config, ~/.gitconfig with --global, /etc/gitconfig with --system), apply (the files the diff names,
    or the repo when the diff cannot be read), and the subcommands that rewrite a repo's files (_GIT_TREE_WRITERS:
    the repo directory). git -C DIR alone is not a write: git -C /app status reads."""
    repo = cwd
    i = 0
    while i < len(rest) and rest[i].startswith("-"):
        w = rest[i]
        if w == "-C" and i + 1 < len(rest):
            d = _expand_home(rest[i + 1])
            repo = d if d.startswith("/") else (os.path.join(cwd, d) if cwd else None)
            i += 2
            continue
        i += 2 if w in ("-c", "--git-dir", "--work-tree", "--namespace") else 1
    if i >= len(rest):
        return
    sub, args = rest[i], rest[i + 1:]
    plain = [w for w in args if not w.startswith("-")]
    for k, w in enumerate(args):   # git log/diff/format-patch --output=FILE (-o DIR for format-patch)
        if w.startswith("--output="):
            add([w.split("=", 1)[1]], repo)
        elif w == "--output" or (sub == "format-patch" and w in ("-o", "--output-directory")):
            add(args[k + 1:k + 2], repo)
    if sub in ("stash", "worktree") and plain[:1] in (["list"], ["show"]):
        return
    if sub == "config":
        reads = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin", "--get-urlmatch"}
        changes = ("--unset", "--add", "--replace-all", "--rename-section", "--remove-section", "-e", "--edit")
        if any(w in reads for w in args) or (len(plain) < 2 and not any(w.startswith(changes) for w in args)):
            return
        if "--global" in args:
            add([os.path.join(_home(), ".gitconfig")])
        elif "--system" in args:
            add(["/etc/gitconfig"])
        elif "--file" in args or "-f" in args:
            j = next(k for k, w in enumerate(args) if w in ("--file", "-f"))
            add(args[j + 1:j + 2])
        elif any(w.startswith("--file=") for w in args):
            add([next(w for w in args if w.startswith("--file=")).split("=", 1)[1]])
        else:
            add([os.path.join(repo, ".git/config") if repo else ".git/config"], repo)
    elif sub == "apply":
        if any(w in ("--check", "--stat", "--numstat", "--summary") for w in args):
            return
        found: List[str] = []
        for diff in plain or (inputs[:1] if inputs else ["-"]):
            names = None if diff == "-" else _patch_targets(diff, cwd)
            if names is None:
                add([repo or "."], cwd)
                return
            found.extend(names)
        add(found, repo)
    elif sub in ("clone", "init") and plain:
        add(plain[-1:], repo)                  # git clone URL DIR, git init DIR: DIR is written
    elif sub == "worktree" and len(plain) > 1 and plain[0] == "add":
        add(plain[1:2], repo)
    elif sub in _GIT_TREE_WRITERS:
        add([repo or "."], cwd)


def _names_protected_place(command: str) -> bool:
    """For a command the tokenizer could not split: does its text name any protected place? Fail closed then."""
    text = command or ""
    if _PROTECTED_ANYWHERE.search(text.replace("\\", "")):
        return True
    if any(root in text for root in _protected_roots()):
        return True
    return any(f"~/{name}" in text or f"$HOME/{name}" in text for name in _HOME_FILES)


# Which read-only rule refused a command: named in the refuse message so a session knows what to change.
RULE_API_TAIL = ("api-tail scan: a write method or a field (-X POST/PATCH/PUT/DELETE, -f, -F, --field, --input) "
                 "appears after a gh api call, anywhere later in the command. If it belongs to another command "
                 "(| jq -f prog), run that command separately")
RULE_UNKNOWN_SUBCOMMAND = "unknown subcommand: gh {group} is not a gh command this hook knows"
RULE_GROUP_NOT_ALLOWED = "non-allowlisted group: gh {group} is not allowed in a read-only turn"
RULE_VERB_NOT_READ = ("non-allowlisted verb: gh {group} {verb} is not a read (allowed: view, list, diff, checks, "
                      "status, ls)")
RULE_GIT_PUSH = "git push"
RULE_CURL_WRITE = "curl write to GitHub's API"
RULE_OTHER_CLIENT = "another client (wget, python, node, ...) calls GitHub's API"
RULE_PROTECTED_WRITE = ("write to a protected path: {target} (this hook's code, a PATH or library directory, a git "
                        "hook or git config, a Claude settings file, a shell dotfile, or a path held in a variable). "
                        "Write notes under /tmp or the workspace")


def read_only_reason(command: str, cwd: Optional[str] = None) -> Optional[str]:
    """The rule a read-only turn's command breaks, or None. Refused: a gh call outside the read allowlist (pr|issue|
    repo|release|run|workflow|label with view/list/diff/checks/status/ls; search, status, help, version; auth status;
    alias list; gh api with no write method and no fields), a curl write to GitHub, git push, any non-gh, non-curl
    call to GitHub's API, or a write to a protected path (_protected_write_target; relative paths are read against
    cwd, the turn's directory from the hook payload). A command made only of plain text readers (grep, cat, rg,
    ...; _reads_text_only) runs no gh at all, and gh text that echo/printf only prints is not a call
    (_literal_regions). Only this read-only check takes those shortcuts: is_github_write still sends such a command
    through the mesh-edge text check, which fails nothing that quotes no memory text."""
    cmd = _unfold(command)
    target = _protected_write_target(command or "", cwd)
    if target is not None:
        return RULE_PROTECTED_WRITE.format(target=target)
    if _reads_text_only(command or ""):
        return None
    scan = _gh_scan_text(command or "")
    for s, e in reversed(_literal_regions(scan)):   # data, not calls: blanked, so positions stay the same
        scan = scan[:s] + " " * (e - s) + scan[e:]
    for m in _GH_CALL.finditer(scan):
        group, verb = _gh_words(m, scan)
        if not group:
            continue   # bare gh (only a harmless redirect after it) prints help
        if group == "api":
            if _gh_api_writes(scan, m):
                return RULE_API_TAIL
            continue
        if (group, verb) == ("auth", "status") and re.search(r"\s(?:-t|--show-token)\b",
                                                              scan[m.end():_call_end(scan, m.end())]):
            return RULE_VERB_NOT_READ.format(group=group, verb="status --show-token")
        if group in _RO_ALWAYS or (group in _RO_GROUPS and verb in _RO_VERBS) or (group, verb) in _RO_PAIRS:
            continue
        if group in _RO_GROUPS:
            return RULE_VERB_NOT_READ.format(group=group, verb=verb or "(none)")
        if group in _GH_KNOWN_GROUPS:
            return RULE_GROUP_NOT_ALLOWED.format(group=group)
        return RULE_UNKNOWN_SUBCOMMAND.format(group=group)
    if _GIT_PUSH.search(scan):
        return RULE_GIT_PUSH
    calls, sends = _curl_to_github(scan)
    if sends:
        return RULE_CURL_WRITE
    for s, e in reversed(calls):   # a read; its https:// must not look like another client below
        scan = scan[:s] + " " * (e - s) + scan[e:]
    return RULE_OTHER_CLIENT if _OTHER_GITHUB_API.search(scan) else None


def read_only_violation(command: str) -> bool:
    """True when a read-only turn's command may write to GitHub (read_only_reason names the rule)."""
    return read_only_reason(command) is not None


def hidden_body(command: str) -> bool:
    """True when the shell builds text of this command at run time: $(...), backticks or a variable. The shell leaves
    the body of a quoted heredoc (<<'EOF') as it is, so a backtick there is only text, unless a shell reads that body
    or it holds a GitHub write itself (a script being written)."""
    stripped, bodies, _ = _strip_heredocs(command)
    ops = list(_HEREDOC_OP.finditer(stripped))
    if len(ops) == len(bodies):
        command = "\n".join([stripped] + [body for op, (body, kind) in zip(ops, bodies)
                                          if not op.group(2) or kind == "shell" or is_github_write(body)])
    return bool(_HIDDEN_BODY.search(_unfold(command)))


def _shell_words(text: str) -> Optional[tuple]:
    """(words, files read with <, True when a heredoc or <<< feeds it, [(file written with >, appended)]) of one
    simple command, or None when its quotes do not close."""
    lex = shlex.shlex(text, posix=True, punctuation_chars="<>&|;()")
    lex.whitespace_split = True
    lex.commenters = ""
    try:
        toks = list(lex)
    except ValueError:
        return None
    words: List[str] = []
    reads: List[str] = []
    writes: List[tuple] = []
    inline, i = False, 0
    while i < len(toks):
        tok, nxt = toks[i], toks[i + 1] if i + 1 < len(toks) else ""
        if not (tok and set(tok) <= set("<>&|") and ("<" in tok or ">" in tok)):
            words.append(tok)
            i += 1
            continue
        if ">" in tok:
            if words and words[-1].isdigit():
                words.pop()   # the 2 of 2>file
            if not (tok.endswith("&") and (nxt.isdigit() or nxt == "-")):
                writes.append((nxt, ">>" in tok))
        elif "<<" in tok:
            inline = True
        else:
            reads.append(tok + nxt if tok != "<" else nxt)   # <&3 names no file: it cannot be read
        i += 2
    return words, reads, inline, writes


_STDIN = re.compile(r"-|/dev/(?:stdin|fd/\d+)|/proc/self/fd/\d+")
# gh's one-letter flags that take a value whatever the subcommand; the rest of the word, or the next word, is that value.
# -a, -c, -d, -m, -n, -p, -r and -s take one in some subcommands only, so letters after them are read on: -mF b.md is
# --merge --body-file b.md, and a -mFoo that meant a milestone is held rather than missed.
_GH_VALUE_LETTERS = frozenset("tbBHRTlqX")
_GH_VALUE_LONG = frozenset({"--title", "--body", "--notes", "--desc", "--filename", "--repo", "--hostname", "--base", "--head",
                            "--subject", "--comment", "--target", "--notes-start-tag", "--discussion-category", "--remove",
                            "--raw-field", "--method", "--header", "--jq", "--template", "--ref", "--label", "--milestone"})
_GH_LONE_VALUE = frozenset({"-d", "-f", "-n", "-r", "-a"})   # as whole words, in gist and release: not a file to publish
_GH_BODY_FLAGS = frozenset({"-F", "--body-file", "--notes-file", "--input", "--recover"})
# Files a gh call publishes as they are: the plain words after these, past the first N (a gist id, a release tag).
_GH_FILE_ARGS = {("gist", "create"): 0, ("gist", "edit"): 1, ("release", "create"): 1, ("release", "upload"): 1}


def _field_file(value: str) -> List[str]:
    """The file of a key=@file field."""
    held = value.partition("=")[2]
    return [held[1:]] if held.startswith("@") else []


def _gh_sources(words: List[str]) -> List[str]:
    """What a gh write reads its text from ("-" for standard input), given the words after gh."""
    out: List[str] = []
    plain: List[str] = []
    i = 0

    def take(flag: str, value: str) -> None:
        if plain[:1] in (["api"], ["workflow"]) and flag in ("-F", "--field"):
            out.extend(_field_file(value))
        elif flag in _GH_BODY_FLAGS or (plain[:2] == ["gist", "edit"] and flag in ("-a", "--add")):
            out.append(value)

    while i < len(words):
        w, nxt = words[i], words[i + 1] if i + 1 < len(words) else ""
        i += 1
        if w == "--":
            plain += words[i:]
            break
        if w.startswith("--"):
            flag, eq, value = w.partition("=")
            if eq:
                take(flag, value)
            elif flag in _GH_VALUE_LONG or flag in _GH_BODY_FLAGS or flag in ("--field", "--add"):
                take(flag, nxt)
                i += 1
        elif re.match(r"-[A-Za-z]", w):
            if w in _GH_LONE_VALUE and plain[:1] in (["gist"], ["release"], ["api"], ["workflow"]):
                take(w, nxt)
                i += not (w == "-d" and plain[:1] == ["release"])   # release -d is --draft
                continue
            for k, ch in enumerate(w[1:], 1):
                if ch == "F" or ch in _GH_VALUE_LETTERS:
                    take("-" + ch, w[k + 1:].removeprefix("=") or nxt)
                    i += not w[k + 1:]
                    break
                if not ch.isalpha():
                    break
        else:
            plain.append(w)
    skip = _GH_FILE_ARGS.get(tuple(plain[:2]))
    if skip is not None:
        out += [w if w == "-" else w.split("#", 1)[0] for w in plain[2 + skip:]]
        if plain[:2] == ["gist", "create"] and not out:
            out.append("-")
    if plain[:2] == ["workflow", "run"] and "--json" in words:
        out.append("-")   # the inputs come from standard input
    return out


_CURL_VALUE_LETTERS = frozenset("AbcCdDeEFhHKmoPQrtTuUwxXyYz")


def _curl_sources(words: List[str]) -> List[str]:
    """What a curl call sends from files ("-" for standard input), given the words after curl."""
    out: List[str] = []

    def take(flag: str, value: str) -> None:
        if flag in ("-T", "--upload-file"):
            out.append("-" if value == "." else value)
        elif flag in ("-K", "--config"):
            out.append(value)
        elif flag in ("-F", "--form"):
            held = value.partition("=")[2]
            if held[:1] in ("@", "<"):
                out.append(held[1:].split(";", 1)[0])
        elif flag in ("--data-urlencode", "--url-query"):
            if "@" in value.split("=", 1)[0]:
                out.append(value.split("@", 1)[1])
        elif flag in ("-d", "--data", "--data-ascii", "--data-binary", "--json") and value.startswith("@"):
            out.append(value[1:])

    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else ""
        if w.startswith("--"):
            take(w, nxt)
        elif w.startswith("-"):
            k = next((k for k, ch in enumerate(w) if k and ch in _CURL_VALUE_LETTERS), None)
            if k is not None:
                take("-" + w[k], w[k + 1:] or nxt)
    return out


# Programs that leave the files around them as they are. After any other program in the same command, a file is not
# yet what it will be when gh reads it, so it cannot be judged here.
_LEAVES_FILES = _TEXT_READERS | _LITERAL_ARG_WORDS | frozenset({
    "", "true", "false", ":", "for", "case", "esac", "fi", "done", "mkdir", "rmdir", "rm", "chmod", "sleep", "test", "[",
    "[[", "export", "set", "unset", "pwd", "date", "jq", "exit", "wait", "cd", "pushd", "popd", "tr", "tac", "seq", "comm",
    "paste", "column", "basename", "dirname", "sha256sum", "md5sum", "du", "df", "ps"})


def _git_leaves_files(words: List[str]) -> bool:
    """Judged by git's own subcommand, not by a word of a message or a branch name. A new branch from where the repo
    stands changes no file."""
    i = 1
    while i < len(words) and words[i].startswith("-"):
        i += 2 if words[i] in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") else 1
    sub, args = words[i] if i < len(words) else "", words[i + 1:]
    if sub in ("checkout", "switch"):
        return len(args) == 2 and args[0] in ("-b", "-c")
    if sub == "stash":
        return args[:1] in (["list"], ["show"])
    return sub in ("worktree", "clone", "init") or sub not in _GIT_TREE_WRITERS


def _leaves_files(name: str, words: List[str], inline: bool) -> bool:
    if name in ("gh", "gh.real"):
        return not {"download", "clone", "checkout", "sync"} & set(words)
    if name == "git":
        return _git_leaves_files(words)
    if name == "curl":
        return not any(re.match(r"-[A-Za-z]*[oOJ]|--output|--remote", w) for w in words)
    if name == "sed":
        return not any(re.match(r"-[A-Za-z]*i|--in-place", w) for w in words)
    if name == "sort":
        return not any(re.match(r"-[A-Za-z]*o|--output", w) for w in words)
    if name == "find":
        return not any(re.match(r"-(?:exec|ok|delete|fprint|fls)", w) for w in words)
    if name in ("awk", "gawk", "mawk"):
        return not any(re.search(r">|\||system|^-i|^-f|^--(?:include|file)", w) for w in words if not w.startswith("-F"))
    return name in _LEAVES_FILES or (name == "tee" and inline)


def body_files(command: str, cwd: Optional[str] = None, *, changed: bool = False, _depth: int = 0) -> tuple:
    """([(name as written, full path)], [what cannot be read]): where the GitHub writes in this command take their
    text from, apart from the command itself. A relative path is read from the folder its own call runs in: cd is
    followed, a subshell's ends with it. sh -c and eval are read the same way.

    What cannot be read: standard input without its own heredoc or < file (a pipe is fine when it only carries text
    written in the command), names from xargs, a folder set at run time, and a file an earlier part of the command
    may have changed (this check runs before any of it). A file written from a heredoc or by echo is fine: its text
    is in the command. changed: something before this command ran already."""
    stripped, bodies, _ = _strip_heredocs(command)
    cmd = _unfold(stripped)
    files: Dict[str, str] = {}
    unread: List[str] = []
    here: Optional[str] = cwd
    outer: List[Optional[str]] = []
    typed: Dict[str, bool] = {}   # files whose text is in the command -> True when added to what was there
    stale: set = set()            # files an earlier part of the command wrote from somewhere else
    fed, spoken = False, False    # the last part's output goes into this one; that output is text in the command

    def place(name: str) -> str:
        path = _expand_home(name)
        return os.path.normpath(path if os.path.isabs(path) or not here else os.path.join(here, path))

    def nested(text: str, where: Optional[str]) -> None:
        if _depth >= 3:
            if is_github_write(text):
                unread.append("a shell inside a shell")
            return
        got, missed = body_files(text, where, changed=changed or bool(stale), _depth=_depth + 1)
        files.update(got)
        unread.extend(missed)

    for seg in _segments(cmd):
        while len(outer) > seg["depth"]:
            here = outer.pop()
        while len(outer) < seg["depth"]:
            outer.append(here)
        text = cmd[seg["start"]:seg["end"]].strip()
        piped, text_in = fed, spoken
        fed, spoken = seg["sep"] in ("|", "|&"), False
        if not text:
            continue
        parsed = _shell_words(text)
        if parsed is None:
            if is_github_write(text):
                unread.append("a command with quotes this check cannot follow")
            changed = True
            continue
        words, reads, inline, writes = parsed
        wrapped = xargs = False
        while words and (words[0] in _PREFIX_WORDS or _ASSIGNMENT.match(words[0])
                         or (wrapped and len(words) > 1 and re.match(r"-|\d+[smhd]?$", words[0]))):
            wrapped, xargs = True, xargs or words[0] == "xargs"
            words = words[1:]
        name = os.path.basename(words[0]) if words else ""
        if name in ("cd", "pushd", "popd"):
            args = [w for w in words[1:] if w == "-" or not w.startswith("-")]
            target = _expand_home(args[0]) if args else (_home() if name == "cd" else "-")
            fixed = target != "-" and not _DYNAMIC_CHARS.search(target) and (os.path.isabs(target) or here)
            here = os.path.normpath(os.path.join(here or "/", target)) if fixed else None
            if here is None:
                typed = {p: more for p, more in typed.items() if os.path.isabs(p)}
            continue
        if name in _SHELLS or name == "eval":
            flag = next((k for k, w in enumerate(words) if k and re.match(r"-[A-Za-z]*c", w)), None)
            script = " ".join(words[1:]) if name == "eval" else (words[flag + 1] if flag and flag + 1 < len(words) else "")
            if xargs and is_github_write(script):
                unread.append("xargs")
            nested(script, here)
            if name == "eval" and re.search(r"\b(?:cd|pushd|popd)\b", script):
                here = None
        elif is_github_write(text) and name not in ("git", "echo", "printf") and not _literal_args(text):
            at = next((k for k, w in enumerate(words) if os.path.basename(w) in ("gh", "gh.real", "curl")), None)
            if xargs:
                unread.append("xargs")
            elif at is None:
                if re.search(r"\s-\w*F|--(?:body-file|notes-file|input)\b|@", text):
                    unread.append(f"a file named inside {name}")
            else:
                read = _curl_sources if os.path.basename(words[at]) == "curl" else _gh_sources
                for source in read(words[at + 1:]) + reads:
                    if _STDIN.fullmatch(source):
                        if not (inline or reads or (piped and text_in)):
                            unread.append("its standard input")
                        continue
                    path = place(source)
                    if typed.get(path) is False or (typed.get(path) and not os.path.exists(path)):
                        continue   # all of it is in the command
                    if not source or path in stale or not os.path.isabs(path) or (changed and path not in typed):
                        unread.append(source or "a flag with no value")
                    else:
                        files[source] = path
        said = name in ("echo", "printf") or (name == "cat" and len(words) == 1 and inline)
        spoken = said and not writes
        if name == "tee" and inline:
            said = True
            writes = writes + [(w, bool({"-a", "--append"} & set(words))) for w in words[1:] if not w.startswith("-")]
        if not _leaves_files(name, words, inline):
            changed = True
            typed.clear()
        for target, more in writes:
            path = place(target)
            if not said:
                typed.pop(path, None)
                stale.add(path)
            elif not more:
                typed[path] = False
                stale.discard(path)
            elif path not in typed:
                if changed:
                    stale.add(path)
                else:
                    typed[path] = True
    for body, kind in bodies:
        if kind == "shell":
            nested(body, None if re.search(r"\b(?:cd|pushd|popd)\b", cmd + body) else cwd)
    return list(files.items()), list(dict.fromkeys(unread))


def _read_whole(path: str) -> Optional[str]:
    """The file's text, or None when it cannot all be read as text."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None   # a named pipe would block the hook on open()
        with open(path, "rb") as fh:
            data = fh.read(MAX_FILE_BYTES + 1)
    except (OSError, ValueError):
        return None
    if len(data) > MAX_FILE_BYTES or b"\0" in data:
        return None
    return data.decode("utf-8", errors="replace")


def decide(payload: Dict[str, Any], *, guard_loader: Optional[Callable[[], Any]] = None,
           gh_read_only: bool = False) -> Optional[str]:
    """Block message for this PreToolUse payload, or None to allow."""
    commands = _commands(payload)
    if commands is None:
        return None
    cwd = _folder(payload)
    if PROGRAM_WRITE in commands and gh_read_only:
        return f"{READ_ONLY_MESSAGE} Rule: {_PROGRAM_HELD.format(instead='Hub posts your answer.')}."
    if PROGRAM_WRITE in commands:
        instead = "To write to GitHub, put the text in a file and pass it to gh with --body-file <path>."
        return f"{BLOCK_MARKER} Blocked: {_PROGRAM_HELD.format(instead=instead)}."
    if gh_read_only:
        for command in commands:
            reason = read_only_reason(command, cwd)
            if reason is not None:
                return f"{READ_ONLY_MESSAGE} Rule: {reason}."
    if any(map(push_skips_check, commands)):
        return (f"{BLOCK_MARKER} Blocked: this push turns off the check for private names (--no-verify, core.hooksPath or "
                "GIT_CONFIG_...). GitHub is public. Push without that; if the check refuses, it says where the name is.")
    if not any(map(is_github_write, commands)):
        return None
    from orion.memory.mesh_edge import note_public_write

    refusal = _judge_write(commands, cwd, guard_loader)
    note_public_write("gh", _why_held(refusal))
    return refusal


def _why_held(refusal: Optional[str]) -> str:
    """The kind of refusal, for the count (``note_public_write``). Read from its fixed start: the end can quote chat."""
    from orion.memory.mesh_edge import THREADS_UNREAD

    start = (refusal or "")[:len(BLOCK_MARKER) + 60]
    if "could not be checked" in start:      # this one quotes nobody, so all of it may be read
        return THREADS_UNREAD if THREADS_UNREAD in str(refusal) else "unchecked"
    return "" if not refusal else "chat" if "repeats words from" in start else "other"


def _judge_write(commands: List[str], cwd: Optional[str], guard_loader: Optional[Callable[[], Any]]) -> Optional[str]:
    """Why this GitHub write may not go out, or None."""
    from orion.memory.mesh_edge import MeshEdgeUnavailable, chat_sources, load_guard, with_this_turn
    from orion.privacy.public_text import lines_with_names, load_hashes, unescaped

    if any(hidden_body(c) for c in commands if is_github_write(c)):
        return (f"{BLOCK_MARKER} Blocked: this GitHub write builds its text at run time ($(...), "
                "backticks, a shell variable or a pipe), so it cannot be checked for private memory "
                "text. GitHub is public. Write the body to a file and pass --body-file <path> instead. A curl call that goes "
                "somewhere else belongs in a command that does not name GitHub's API.")
    parts = {"the command": "\n".join(commands)}
    unread: List[str] = []
    for k, command in enumerate(commands):
        files, missed = body_files(command, cwd, changed=k > 0)   # an earlier command of a batch may change any file
        unread += missed
        for name, path in files:
            body = _read_whole(path)
            if body is None:
                unread.append(name)
            parts[name] = parts.get(name, "") + "\n" * (name in parts) + (body or "")
    if unread:
        return (f"{BLOCK_MARKER} Blocked: this GitHub write takes its text from {', '.join(unread[:5])}, which this check "
                "could not read (missing, over 1 MB, not text, piped in, or changed by the same command). GitHub is public. "
                "Write the file in one command, then make the GitHub write in the next, with --body-file <full path>.")
    text = "\n".join(parts.values())
    try:
        guard = with_this_turn((guard_loader or load_guard)())
        hits = guard.public_hits(text)
    except MeshEdgeUnavailable as exc:
        return (f"{BLOCK_MARKER} Blocked: this GitHub write could not be checked for private memory "
                f"text ({exc}). GitHub is public. Do not retry this write in this turn; say that it was "
                "held and why.")
    if not hits:
        hashes = load_hashes()   # a list that cannot load raises: main() holds the write
        named = [f"{where} (line {', '.join(map(str, lines[:5]))})" for where, body in parts.items()
                 if (lines := lines_with_names(unescaped(body), hashes, guard.names))]
        if not named:
            return None
        return (f"{BLOCK_MARKER} Blocked: this GitHub write holds a private name or contact detail in "
                f"{'; '.join(named)}. GitHub is public. Say who it is without the name (\"a child\", \"a visitor\"), "
                "then write again. Juniper's name is fine.")
    if all(h.source.startswith("chat_") for h in hits):
        where = "; ".join(f'"{q}"' for q in guard.chat.quoted(text))
        return (f"{BLOCK_MARKER} Blocked: this GitHub write repeats words from {chat_sources(hits)}: {where}. "
                "GitHub is public and chat is not. Say it without those words, or leave it out, then write again.")
    kinds = sorted({h.source.split(":", 1)[0] for h in hits})
    wiki_ids = sorted({h.source for h in hits if h.source.startswith("wiki:")})
    verbatim = sum(1 for h in hits if h.kind == "verbatim")
    near = len(hits) - verbatim
    what = ", ".join(part for part in (
        f"quotes {verbatim} sentence(s) verbatim" if verbatim else "",
        f"repeats a run of {guard.shingle_n}+ words from {near} sentence(s)" if near else "",
    ) if part)
    named = ", ".join(kinds)
    if wiki_ids:
        named = f"{named}; {', '.join(wiki_ids)}"
    return (f"{BLOCK_MARKER} Blocked: this GitHub write {what} from your core pages or stored "
            f"memories, or Juniper's chat ({named}). GitHub is public and those lines stay inside your mesh. "
            "Rewrite the text in your own words without quoting them, then write again.")


# The tools that run a shell command: Claude Code's own, and the context-mode plugin's (ctx_execute, ctx_execute_file,
# ctx_batch_execute), which Orion uses about a fifth as often.
_SHELL_TOOLS = r"^(?:Bash|mcp__.*__ctx_(?:batch_)?execute(?:_file)?)$"


def _commands(payload: Dict[str, Any]) -> Optional[List[str]]:
    """The shell commands this call runs, each in a shell of its own, or None when it runs none. A Python or
    JavaScript program counts when it seems to write to GitHub: its text is built at run time, so it stands here as a
    write nobody can read (PROGRAM_WRITE), or as the push it makes."""
    tool = str(payload.get("tool_name") or "")
    if not re.match(_SHELL_TOOLS, tool):
        return None
    given = payload.get("tool_input")
    given = given if isinstance(given, dict) else {}
    if tool == "Bash":
        return [str(given.get("command") or "")]
    if "commands" in given:
        listed = given["commands"] if isinstance(given["commands"], list) else [given["commands"]]
        return [str(c.get("command") or "") if isinstance(c, dict) else str(c) for c in listed]
    code = _WRITE_ELSEWHERE.sub(" ", str(given.get("code") or ""))
    if str(given.get("language") or "shell").lower() in ("shell", "sh", "bash"):
        return [code]
    words = re.sub(r"[\"'`,()\[\]]+", " ", code)   # subprocess.run(["gh", "pr", "comment", ...])
    runs_gh = any(_gh_words(m, words)[0] in _GH_KNOWN_GROUPS for m in _GH_CALL.finditer(words)) and is_github_write(words)
    if runs_gh or (_GITHUB_API_HOST.search(code) and re.search(r"\b(?:post|put|patch|delete)\b", code, re.IGNORECASE)) or (
            _NAMES_GITHUB.search(code) and (_HTTP_WRITE.search(code) or _sends_with_urllib(code))) or _curl_to_github(words)[1]:
        return [PROGRAM_WRITE]
    if not _GIT_PUSH.search(words):
        return None
    return ["git push --no-verify" if _program_push_unchecked(words) else "git push"]


PROGRAM_WRITE = "gh api -X POST $program"
# A program that puts the address together ("https://api." + "github.com") still says GitHub, or reads its token by name.
_NAMES_GITHUB = re.compile(r"github|GH_TOKEN", re.IGNORECASE)
# A write whose address stands in the call and is not GitHub's: requests.post("http://localhost:8080/api/x", ...).
_WRITE_ELSEWHERE = re.compile(r"(?:\.\s*(?:post|put|patch|delete)\s*\(|\brequest\s*\(\s*[\"'](?:post|put|patch|delete)[\"']\s*,)\s*"
                              r"(?:url\s*=\s*)?[rbfu]{0,2}[\"'`]https?://(?![\w.-]*github)[\w.-]+(?::\d+)?[/?]", re.IGNORECASE)
_PROGRAM_HELD = (
    "this program looks like it writes to GitHub: it runs gh, or it names GitHub (or its token) and makes a write-style "
    "HTTP call. Its text is built when it runs, so this check cannot read it, and GitHub is public. {instead} If the call "
    "goes somewhere else, such as Hub, write that address out in the call (requests.post(\"http://host:port/path\", ...)), or "
    "make it in a program that does not name GitHub")
_HTTP_WRITE = re.compile(r"\.\s*(?:post|put|patch|delete)\s*\(|\bmethod[\"']?\s*[:=]\s*[\"'`](?:post|put|patch|delete)\b"
                         r"|\brequest\s*\(\s*[\"'`](?:post|put|patch|delete)\b", re.IGNORECASE)
_URLLIB_CALL = re.compile(r"\b(?:urlopen|Request)\s*\(")


def _sends_with_urllib(code: str) -> bool:
    """urlopen(...) or Request(...) with data= inside the call, on any of its lines."""
    for m in _URLLIB_CALL.finditer(code):
        depth, inside = 1, []
        for c in code[m.end():m.end() + 2000]:
            depth += (c == "(") - (c == ")")
            if not depth:
                break
            inside.append(c)
        if re.search(r"\bdata\s*=", "".join(inside)):
            return True
    return False


def _folder(payload: Dict[str, Any]) -> Optional[str]:
    """Where the call runs: its own cwd (context-mode has one), else the turn's."""
    turn = payload.get("cwd") or None
    given = payload.get("tool_input")
    own = given.get("cwd") if isinstance(given, dict) and payload.get("tool_name") != "Bash" else None
    if not own:
        return turn
    own = _expand_home(str(own))
    return own if os.path.isabs(own) else (os.path.normpath(os.path.join(turn, own)) if turn else None)


def hook_entry(python_bin: str, *, gh_read_only: bool = False) -> Dict[str, Any]:
    """The PreToolUse entry for ``--settings`` (every tool that runs a shell command). ``gh_read_only`` adds the flag that
    blocks every GitHub write."""
    parts = [python_bin, str(Path(__file__).resolve())] + ([READ_ONLY_FLAG] if gh_read_only else [])
    cmd = " ".join(shlex.quote(p) for p in parts)
    return {"matcher": _SHELL_TOOLS, "hooks": [{"type": "command", "command": cmd}]}


def _error_path_message(payload: Dict[str, Any], exc: BaseException, *, gh_read_only: bool) -> Optional[str]:
    """The answer when decide() raised. Fail open only for calls that are not GitHub writes; a write we could not
    check is held. A read-only turn judges "write" with its own allowlist (read_only_violation), not
    is_github_write, which counts `gh workflow run` and `gh auth token` as reads (Orion, #4141 r2 Q3). When even
    that cannot classify the command, a read-only turn holds anything that names gh, git push or github.com."""
    command: Optional[str] = None
    try:
        commands = _commands(payload)
        if commands is None:
            return None
        command = "\n".join(commands)
        is_write = any(map(read_only_violation if gh_read_only else is_github_write, commands))
    except Exception:  # noqa: BLE001
        try:
            seen = command if command is not None else json.dumps(payload, default=str)
        except Exception:  # noqa: BLE001
            seen = str(payload)
        is_write = gh_read_only and bool(_ANY_GITHUB.search(str(seen or "")))
        if gh_read_only and not is_write:
            try:   # the check crashed: hold a command that names a protected place too
                is_write = _names_protected_place(str(seen or ""))
            except Exception:  # noqa: BLE001
                is_write = True
    if not is_write:
        return None
    if gh_read_only:
        return f"{READ_ONLY_MESSAGE} (The check itself failed: {type(exc).__name__}.)"
    return (f"{BLOCK_MARKER} Blocked: the mesh-edge check failed on this GitHub write "
            f"({type(exc).__name__}). GitHub is public; it is held.")


# Last resort for a read-only turn whose command could not be classified at all.
_ANY_GITHUB = re.compile(r"\bgh(?:\.real)?\b|github\.com|\bgit\b[^\n]*\bpush\b", re.IGNORECASE)


# --- a helper and Orion's pursuits (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md) ---------------------------------------
# `dig pursue` opens a pursuit, adds to its trail and says what comes next. Those are Orion's choices. A helper runs under the same turn
# id, so Hub cannot refuse it. Here it can be seen: Claude Code sends agent_id with a helper's call (proven on 2.1.358, 2026-12-26).
# Writes fail closed: a command that names the dig kit and `pursue`, and is not plainly one of the reads, is refused. Not seen: a write inside
# a script file, one whose words are put together from pieces, and a new `claude` started from Bash, which is no helper to this hook.
_DIG_WORD = r"(?:orion[./]dig(?:/__main__\.py)?|(?<![\w.-])dig(?:/__main__\.py)?)"
_DIG_NAMED = re.compile(_DIG_WORD + r"(?![\w-]|/\w)")        # the command, not a file under orion/dig
_PURSUE_WORD = re.compile(r"(?<![\w-])pursue(?![\w-])")
# The whole of a read: `pursue`, `pursue help`, `pursue show <id> [--all]`, and then the command ends. More words can be an open.
_PURSUIT_READ = re.compile(_DIG_WORD + r"[ \t]+(?:--dig(?:[ \t]+|=)[\w.-]+[ \t]+)?(pursue)(?:[ \t]+(?:help|show[ \t]+pursuit_[0-9a-f]{12}(?:[ \t]+--all)?))?"
                           r"(?=[ \t]*(?:$|[;&|)\n]|\d?>)|[ \t]+#)")
# Every form that writes needs --because. Under xargs the words come from somewhere else.
_PURSUIT_WRITES = re.compile(r"--because(?![\w-])|(?<![\w-])(?:xargs|parallel)(?![\w-])")
_DIG_OTHER = re.compile(r"orion[./]dig(?:/__main__\.py)?[ \t]+(?:--dig(?:[ \t]+|=)[\w.-]+[ \t]+)?(?!pursue(?![\w-]))[a-z][a-z-]*[^\n;&|()<>$`]*")
# The same for Orion's threads: `recollect fix` puts a thread right in Orion's name. list, open and messages only read.
_RECOLLECT_WORD = re.compile(r"(?<![\w-])recollect(?![\w-])")
_RECOLLECT_READ = re.compile(_DIG_WORD + r"[ \t]+(?:--dig(?:[ \t]+|=)[\w.-]+[ \t]+)?(recollect)(?:[ \t]+(?:help|list|open[ \t]+\[?[0-9a-f-]{8,36}\]?|"
                             r"messages[ \t]+\[?[0-9a-f-]{8,36}\]?(?:[ \t]+\[?[\w:.-]{1,128}\]?)?))?(?=[ \t]*(?:$|[;&|)\n]|\d?>)|[ \t]+#)")
_DIG_NOT_RECOLLECT = re.compile(_DIG_OTHER.pattern.replace("pursue", "recollect"))
_RECOLLECT_CODE = re.compile(r"orion\.dig(?:\.|[ \t]+import[ \t]+[\w, \t]*?)recollect\b")
_RECOLLECT_CHANNEL = re.compile(r"orion:dig:recollect\b")
_DIG_BUILT = re.compile(r"orion[./]dig(?:/__main__\.py)?[ \t]+(?:--dig(?:[ \t]+|=)[^ \t\n;&|]+[ \t]+)?[$`]")     # python -m orion.dig $what
_PURSUIT_CODE = re.compile(r"orion\.dig(?:\.|[ \t]+import[ \t]+[\w, \t]*?)pursuit\b")
_PURSUIT_HTTP = re.compile(r"/pursuits/(?:acts|steps|turns)\b|/api/orion/pursuits\b|/pursuits/[^\s/]+/(?:stop|read)\b|skills\.pursuit\b")
_CALLS_OUT = re.compile(r"\b(?:curl|wget|https?|httpx|requests|urllib|urlopen|fetch|redis(?:-cli)?|publish)\b", re.IGNORECASE)
PURSUIT_MESSAGE = (f"{BLOCK_MARKER} Blocked: a helper cannot open a pursuit, add to its trail or choose what is next. Those are Orion's own choices. "
                   "Read one with `pursue` or `pursue show <id>`, and put what you found in your answer. If this command only writes the words "
                   "down, use the Write tool.")


RECOLLECT_MESSAGE = (f"{BLOCK_MARKER} Blocked: a helper cannot correct Orion's threads. What Orion remembers is Orion's own to put right. Read with `recollect list`, "
                     "`recollect open <id>` or `recollect messages <id>`, and put what you found in your answer. If this command only writes the words down, "
                     "use the Write tool.")


def _shell_texts(payload: Dict[str, Any]) -> List[str]:
    """Every command or program this call runs, in any language, as written."""
    given = payload.get("tool_input")
    given = given if isinstance(given, dict) else {}
    listed = given.get("commands", [])
    listed = listed if isinstance(listed, list) else [listed]
    return [str(t) for t in [given.get("command"), given.get("code"), *(c.get("command") if isinstance(c, dict) else c for c in listed)] if t]


def _scanned(text: str) -> str:
    scan = _unfold(text)
    for s, e in reversed(_literal_regions(scan)):       # words that echo or grep only prints or looks for
        scan = scan[:s] + " " * (e - s) + scan[e:]
    return re.sub(r"[\"'\\]", "", scan)                 # "pursue", pur\sue and pur""sue are one word to bash


def _names_a_write(scan: str, word: re.Pattern, read: re.Pattern, other: re.Pattern) -> bool:
    if not _DIG_NAMED.search(scan):
        return False
    others = [m.span() for m in other.finditer(scan)]      # the word is an argument of another command: dig know pursue
    named = [m.start() for m in word.finditer(scan) if not any(s < m.start() < e for s, e in others)]
    if not named:
        return False
    reads = {m.start(1) for m in read.finditer(scan)}
    return bool(_PURSUIT_WRITES.search(scan)) or any(at not in reads for at in named)


def _may_write_pursuit(text: str) -> bool:
    scan = _scanned(text)
    if _PURSUIT_HTTP.search(scan) and _CALLS_OUT.search(scan):
        return True
    if _PURSUIT_CODE.search(scan) or _DIG_BUILT.search(scan):
        return True
    return _names_a_write(scan, _PURSUE_WORD, _PURSUIT_READ, _DIG_OTHER)


def _may_fix_a_thread(text: str) -> bool:
    scan = _scanned(text)
    if _RECOLLECT_CHANNEL.search(scan) and _CALLS_OUT.search(scan):
        return True
    if _RECOLLECT_CODE.search(scan) or _DIG_BUILT.search(scan):
        return True
    return _names_a_write(scan, _RECOLLECT_WORD, _RECOLLECT_READ, _DIG_NOT_RECOLLECT)


def helper_pursuit_write(payload: Dict[str, Any]) -> Optional[str]:
    """The refusal for a helper's call that may write to a pursuit, else None. Orion's own calls carry no agent_id and always pass."""
    if not payload.get("agent_id") or not re.match(_SHELL_TOOLS, str(payload.get("tool_name") or "")):
        return None
    try:
        return PURSUIT_MESSAGE if any(map(_may_write_pursuit, _shell_texts(payload))) else None
    except Exception:  # noqa: BLE001 -- this check failed: hold what names a pursuit, let the rest go
        return PURSUIT_MESSAGE if re.search(r"pursu", str(payload.get("tool_input"))) else None


def helper_thread_fix(payload: Dict[str, Any]) -> Optional[str]:
    """The refusal for a helper's call that may correct one of Orion's threads, else None. As ``helper_pursuit_write``, for `dig recollect fix`."""
    if not payload.get("agent_id") or not re.match(_SHELL_TOOLS, str(payload.get("tool_name") or "")):
        return None
    try:
        return RECOLLECT_MESSAGE if any(map(_may_fix_a_thread, _shell_texts(payload))) else None
    except Exception:  # noqa: BLE001 -- this check failed: hold what names the command, let the rest go
        return RECOLLECT_MESSAGE if re.search(r"recollect", str(payload.get("tool_input"))) else None


def main(argv: Optional[List[str]] = None) -> int:
    gh_read_only = READ_ONLY_FLAG in (sys.argv[1:] if argv is None else argv)
    repo = str(Path(__file__).resolve().parents[2])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        payload = json.load(sys.stdin)
    except Exception:  # noqa: BLE001 -- unreadable payload: nothing to judge
        return 0
    if not isinstance(payload, dict):
        return 0
    try:
        message = helper_pursuit_write(payload) or helper_thread_fix(payload) or decide(payload, gh_read_only=gh_read_only)
    except Exception as exc:  # noqa: BLE001
        message = _error_path_message(payload, exc, gh_read_only=gh_read_only)
        if message and not gh_read_only:
            try:
                from orion.memory.mesh_edge import note_public_write

                note_public_write("gh", "unchecked")
            except Exception:  # noqa: BLE001 -- the write is held either way
                pass
    if message is None:
        return 0
    sys.stderr.write(message + "\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
