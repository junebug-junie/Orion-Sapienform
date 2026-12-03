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
_GH_CALL = re.compile(r"(?:^|[\s;&|()`$/\"'])gh(?:\.real)?[ \t]+([a-z-]+)(?:[ \t]+([a-z-]+))?", re.IGNORECASE)
_GH_READ_VERBS = frozenset({"view", "list", "status", "diff", "checks", "browse", "search", "ls"})
_GH_READ_GROUPS = frozenset({"auth", "help", "version", "completion", "config", "alias", "search", "browse",
                             "status", "run", "workflow", "cache", "extension", "codespace", "gpg-key", "ssh-key"})
# gh's own flags in the subcommand place. _GH_CALL reads `gh --version` as a subcommand named "--version", which
# no list had, so a read-only round-up turn was refused `gh --version` (Orion, PR #4134 r3 Q7). Mapped to the plain
# subcommand they mean (only when nothing follows them in that call, _gh_group); any other leading flag stays
# unknown, so it is still checked, never trusted.
_GH_GLOBAL_FLAGS = {"--version": "version", "--help": "help", "-h": "help"}


_GH_CALL_END = re.compile(r"[\n;&|)]")


def _gh_group(m: "re.Match[str]", cmd: str) -> str:
    """The subcommand of one gh call. A help/version flag counts as its subcommand only when it is the LAST word of
    that call (`gh --version`, `gh --help | head`); `gh -h pr comment ...` or `gh --version -R o/r pr merge 5`
    keep the raw flag, which no list has, so they are checked."""
    group = (m.group(1) or "").lower()
    if group in _GH_GLOBAL_FLAGS:
        rest = _GH_CALL_END.split(cmd[m.end(1):], maxsplit=1)[0]
        if not rest.strip():
            return _GH_GLOBAL_FLAGS[group]
    return group


_GH_API_WRITE = re.compile(
    r"(?:-X\s*|--method[\s=]+)(?:POST|PATCH|PUT|DELETE)|\s(?:-f|-F|--field|--raw-field|--input)[\s=]"
    # gh also takes the value joined to the short flag (-ftitle=x, -Fbody=@b.md): code review of PR #4268 r3.
    r"|\s-f\S", re.IGNORECASE)
_CURL_GITHUB = re.compile(r"\bcurl\b[^\n]*(?:api\.github\.com|uploads\.github\.com)", re.IGNORECASE)
_CURL_WRITE = re.compile(
    r"\s(?:-d|--data(?:-raw|-binary|-urlencode)?|--json|-F|--form|-T|--upload-file)(?:[\s=@]|$)"
    r"|-X\s*(?:POST|PATCH|PUT)|\s-d@", re.IGNORECASE)
_FILE_FLAGS = {"--body-file", "-F", "--input", "--json", "--notes-file", "-T", "--upload-file"}
_REDIRECT = re.compile(r"<\s*([^\s<>|;&]+)")
# A body Orion's shell builds at run time: the hook cannot read it, so it cannot clear it.
_HIDDEN_BODY = re.compile(r"\$\(|`|\$\{?[A-Za-z_]")


def _unfold(command: str) -> str:
    return (command or "").replace("\\\n", " ")


def _gh_api_writes(cmd: str, m: "re.Match[str]") -> bool:
    """A `gh api` call with a write method or a field ANYWHERE after it in the command, fail closed. Cutting the
    tail at the first newline let `gh api /repos/o/r/issues` + newline + `  -X POST` (or `-f title=x`) pass, a call
    the shell may still read as one (Orion, PR #4268 r3 Q1). Deciding where the call ends is the hole, so the hook
    does not: a later `-f` of another command (`| jq -f prog`) refuses too, a false refusal the session can split."""
    return bool(_GH_API_WRITE.search(" " + cmd[m.end(1):]))


def is_github_write(command: str) -> bool:
    cmd = _unfold(command)
    for m in _GH_CALL.finditer(cmd):
        group, verb = _gh_group(m, cmd), (m.group(2) or "").lower()
        if group == "api":
            if _gh_api_writes(cmd, m):
                return True
            continue
        if group in _GH_READ_GROUPS or verb in _GH_READ_VERBS:
            continue
        return True
    return bool(_CURL_GITHUB.search(cmd) and _CURL_WRITE.search(cmd))


# Read-only mode (session round-up turns): the only gh calls allowed. Anything else that starts gh is refused,
# whatever is_github_write says (it treats the run/workflow groups as reads; `gh workflow run` is not).
_RO_GROUPS = frozenset({"pr", "issue", "repo", "release", "run", "workflow", "label"})
_RO_VERBS = frozenset({"view", "list", "diff", "checks", "status", "ls"})
_RO_ALWAYS = frozenset({"search", "status", "help", "version"})
_GIT_PUSH = re.compile(r"(?:^|[\s;&|()`$/])git\s+(?:-\S+\s+(?:\S+\s+)?)*push\b", re.IGNORECASE)
# Any other client than gh/curl talking to GitHub's API (wget, python, node, httpie): the hook cannot classify it.
_OTHER_GITHUB_API = re.compile(r"\b(?:wget|python3?|node|deno|ruby|perl|https?|xh)\b[^\n]*(?:api|uploads)\.github\.com",
                               re.IGNORECASE)


# gh's real top-level commands: a group here that the allowlist lacks is a known command this turn may not run; any
# other word in the subcommand place (a flag, a typo) is an unknown subcommand. Only the refuse message differs.
_GH_KNOWN_GROUPS = frozenset({"alias", "api", "attestation", "auth", "browse", "cache", "codespace", "completion",
                              "config", "copilot", "extension", "gist", "gpg-key", "help", "issue", "label", "org",
                              "pr", "project", "release", "repo", "ruleset", "run", "search", "secret", "ssh-key",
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


# Writes a read-only turn may not make (Orion, PR #4364 r1 Q1). The gh shim and the real gh are read-only bind
# mounts from the host (services/orion-hub and orion-harness-governor docker-compose.yml, `:ro`), so the host's shim
# cannot be rewritten from a turn. But the turn runs as root inside the container: a rewritten
# /app/orion/fcc/mesh_edge_hook.py would switch this hook off for every later turn, a `gh` written into a PATH
# directory could shadow the shim if PATH order ever changes, and a file in .git/hooks or a dotfile runs in a later
# shell. Each of those outlives the turn, so the common shell forms are refused here. Notes go under /tmp or the
# workspace. This is a speed bump, not a wall: it reads only the command text, so a write from inside a program
# (python's open()), through a symlink, or by a tool not listed here is not seen. The wall is the container's own
# filesystem (issue #4374).
_WRITE_ALL_ARGS = frozenset({"tee", "mv", "rm", "unlink", "chmod", "chown", "chgrp", "touch", "truncate", "mkdir",
                             "mkfifo", "shred"})
_WRITE_LAST_ARG = frozenset({"cp", "install", "ln", "rsync", "scp"})   # the last argument (or -t DIR) is written
_WRITE_OPTION = {"curl": ("-o", "--output"), "wget": ("-O", "--output-document"), "sort": ("-o", "--output"),
                 "tar": ("-C", "--directory"), "git": ("-C",)}   # the value of this option is written
# Words that come before the command they run: reserved words, and wrappers that run their arguments as a command.
_PREFIX_WORDS = frozenset({"{", "}", "!", "if", "then", "else", "elif", "do", "while", "until", "time", "sudo",
                           "env", "nice", "nohup", "timeout", "command", "exec", "xargs", "builtin", "stdbuf"})
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh"})
_PROTECTED_TARGET = re.compile(
    r"(?:^|/)(?:gh|gh\.real|gh_shim\.sh|install_gh_shim\.sh|github_app_bot\.py|mesh_edge_hook\.py)$"
    r"|^/$|^/(?:usr|bin|sbin|lib|lib32|lib64|libx32|etc|app|opt|root|home|boot|proc|sys)(?:/|$)"
    r"|^/dev/(?!null$|stdout$|stderr$|fd/)"           # /dev/tcp/host/port opens a socket
    r"|(?:^|/)\.(?:git|claude|ssh|config|local|github|bashrc|profile|bash_profile|bash_login|bash_logout|zshrc"
    r"|zprofile|inputrc|gitconfig|netrc)(?:/|$)"      # git hooks and files a later shell or tool runs
    r"|^\.\.(?:/|$)"                                  # a relative path that climbs out of the workspace
    r"|^~|[$`{}*?\[]")                                # a home path, or a target built or globbed at run time


def _protected(target: str, cwd_moved: bool) -> bool:
    if not target:
        return False
    if cwd_moved and not target.startswith("/"):
        return True   # after cd/pushd a relative target can be anywhere
    norm = os.path.normpath(target) if target.startswith("/") or ".." in target else target
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    return bool(_PROTECTED_TARGET.search(target) or _PROTECTED_TARGET.search(norm))


def _protected_write_target(command: str, _depth: int = 0) -> Optional[str]:
    """The first protected path this command writes, or None: a redirect target, tee/mv/rm/chmod/... arguments, the
    last argument (or -t DIR) of cp/install/ln, dd of=, sed -i / perl -i files, curl -o, wget -O, sort -o, tar -C,
    git -C. Wrapper words (sudo, env, timeout, xargs, if/then, VAR=x) are skipped, and the string of `sh -c` or
    `eval` is checked the same way. A speed bump, not a wall: it reads only the command text, so a write from
    inside a program, through a symlink, or by a tool not listed here is not seen (issue #4374 is the wall)."""
    cmd = _unfold(command)
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=";&|()<>")
    lex.whitespace_split = True
    lex.commenters = ""
    try:
        tokens = list(lex)
    except ValueError:
        tokens = re.split(r"\s+|(?<=>)", cmd)
    targets: List[str] = []
    nested: List[str] = []
    words: List[str] = []
    cwd_moved = False

    def close() -> None:
        nonlocal cwd_moved
        via_xargs = False
        while words and (words[0] in _PREFIX_WORDS or _ASSIGNMENT.match(words[0])
                         or (words[0].startswith("-") and len(words) > 1)
                         or (words[0].isdigit() and len(words) > 1)):
            via_xargs = via_xargs or words[0] == "xargs"
            words.pop(0)   # timeout 5 cp ..., nice -n 5 tee ..., env -i X=1 cp ...
        if not words:
            return
        name, rest = words[0].rsplit("/", 1)[-1], words[1:]
        args = [w for w in rest if not w.startswith("-")]
        if name in {"cd", "pushd"}:
            cwd_moved = True
        elif name in _SHELLS:
            for i, w in enumerate(rest[:-1]):
                if w.startswith("-") and "c" in w[1:] and not w.startswith("--"):
                    nested.append(rest[i + 1])
        elif name == "eval":
            nested.append(" ".join(rest))
        elif name in _WRITE_ALL_ARGS:
            targets.extend(args)
        if via_xargs and (name in _WRITE_ALL_ARGS or name in _WRITE_LAST_ARG or name == "dd"):
            targets.append("$(xargs input)")   # the paths come from stdin: unknown, so held
        if name in _WRITE_ALL_ARGS or name in _WRITE_LAST_ARG:
            if name in _WRITE_LAST_ARG:
                targets.extend(args[-1:])
            for i, w in enumerate(rest):
                if w == "--target-directory" or (w.startswith("-") and not w.startswith("--") and w.endswith("t")):
                    targets.extend(rest[i + 1:i + 2])
                elif w.startswith("--target-directory="):
                    targets.append(w.split("=", 1)[1])
                elif w.startswith("-") and not w.startswith("--") and "t" in w[1:-1]:
                    targets.append(w[w.index("t", 1) + 1:])   # -t/usr/local/bin, -at/usr/local/bin
        elif name == "dd":
            targets.extend(w[3:] for w in rest if w.startswith("of="))
        elif name in {"sed", "perl"} and any(w.startswith("--in-place") or (w.startswith("-") and not
                                             w.startswith("--") and "i" in w[1:]) for w in rest):
            def script_flag(w: str) -> bool:
                return w in {"-e", "-f", "--expression", "--file"} or (
                    name == "perl" and w.startswith("-") and not w.startswith("--") and w.endswith("e"))
            if any(script_flag(w) for w in rest):   # the word after -e / -pe is the script
                files = [w for j, w in enumerate(rest) if not w.startswith("-") and not (j and script_flag(rest[j - 1]))]
            else:
                files = args[1:]   # the first plain word is the script
            targets.extend(files)
        elif name in _WRITE_OPTION:
            opts = _WRITE_OPTION[name]
            for i, w in enumerate(rest):
                if w in opts:
                    targets.extend(rest[i + 1:i + 2])
                elif any(w.startswith(o + "=") for o in opts if o.startswith("--")):
                    targets.append(w.split("=", 1)[1])
                elif any(w.startswith(o) and len(w) > len(o) for o in opts if not o.startswith("--")):
                    targets.append(w[2:])
        words.clear()

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if ">" in tok and set(tok) <= set("<>&|"):
            # a redirect: the next word is its target (2>&1 and >&2 name a descriptor, not a file)
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if nxt and not (tok.endswith("&") and nxt.isdigit()) and nxt != "&":
                targets.append(nxt)
            i += 2
            continue
        if tok and set(tok) <= _SEPARATOR_CHARS:
            close()
        elif tok.isdigit() and i + 1 < len(tokens) and ">" in tokens[i + 1]:
            pass   # the 2 of 2>file
        else:
            words.append(tok)
        i += 1
    close()
    for target in targets:
        if _protected(target, cwd_moved):
            return target
    if _depth < 3:
        for inner in nested:
            found = _protected_write_target(inner, _depth + 1)
            if found is not None:
                return found
    return None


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
RULE_PROTECTED_WRITE = ("write to a protected path: {target} (the gh shim, a system or PATH directory, /app, a dotfile "
                        "or .git, a device, or a path built at run time). Write notes under /tmp or the workspace")


def read_only_reason(command: str) -> Optional[str]:
    """The rule a read-only turn's command breaks, or None. Refused: a gh call outside the read allowlist (pr|issue|
    repo|release|run|workflow|label with view/list/diff/checks/status/ls; search, status, help, version; gh api with
    no write method and no fields), a curl write to GitHub, `git push`, or any non-gh, non-curl call to GitHub's
    API, or a write to a protected path (_protected_write_target). A command made only of plain text readers (grep, cat, rg, ...; _reads_text_only) runs no gh at all. Only
    this read-only check takes that fast path: is_github_write still sends such a command through the mesh-edge
    text check, which fails nothing that quotes no memory text."""
    cmd = _unfold(command)
    target = _protected_write_target(command or "")
    if target is not None:
        return RULE_PROTECTED_WRITE.format(target=target)
    if _reads_text_only(command or ""):
        return None
    for m in _GH_CALL.finditer(cmd):
        group, verb = _gh_group(m, cmd), (m.group(2) or "").lower()
        if group == "api":
            if _gh_api_writes(cmd, m):
                return RULE_API_TAIL
            continue
        if group in _RO_ALWAYS or (group in _RO_GROUPS and verb in _RO_VERBS):
            continue
        if group in _RO_GROUPS:
            return RULE_VERB_NOT_READ.format(group=group, verb=verb or "(none)")
        if group in _GH_KNOWN_GROUPS:
            return RULE_GROUP_NOT_ALLOWED.format(group=group)
        return RULE_UNKNOWN_SUBCOMMAND.format(group=group)
    if _GIT_PUSH.search(cmd):
        return RULE_GIT_PUSH
    if _CURL_GITHUB.search(cmd):
        return RULE_CURL_WRITE if _CURL_WRITE.search(cmd) else None
    return RULE_OTHER_CLIENT if _OTHER_GITHUB_API.search(cmd) else None


def read_only_violation(command: str) -> bool:
    """True when a read-only turn's command may write to GitHub (read_only_reason names the rule)."""
    return read_only_reason(command) is not None


def referenced_files(command: str) -> List[str]:
    """Paths a GitHub write reads its body from: ``--body-file X``, ``-F X``, ``--input X``,
    ``field=@X``, ``-d @X`` / ``-d@X``, ``--json @X`` and ``< X`` redirects."""
    cmd = _unfold(command)
    paths: List[str] = [m.group(1) for m in _REDIRECT.finditer(cmd) if not m.group(1).startswith("<")]
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        tokens = cmd.split()
    for i, tok in enumerate(tokens):
        if tok in _FILE_FLAGS and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            # gh api -F key=value is a field, not a file; key=@path still reads a file.
            if "=" in nxt and not nxt.split("=", 1)[1].startswith("@"):
                continue
            paths.append(nxt.split("=", 1)[1][1:] if "=@" in nxt else nxt.lstrip("@"))
        elif tok.startswith(("--body-file=", "--input=", "--notes-file=")):
            paths.append(tok.split("=", 1)[1])
        elif "=@" in tok:
            paths.append(tok.split("=@", 1)[1])
        elif tok.startswith("-d@") or tok.startswith("--data@"):
            paths.append(tok.split("@", 1)[1])
        elif tok.startswith("@") and i > 0 and tokens[i - 1] in {"-d", "--data", "--data-binary", "--data-raw", "--json"}:
            paths.append(tok[1:])
    return list(dict.fromkeys(p for p in paths if p and p != "-"))


def hidden_body(command: str) -> bool:
    """True when the write's body comes from somewhere the hook cannot read: stdin without a
    redirect or heredoc, ``$(...)``, backticks or a shell variable."""
    cmd = _unfold(command)
    if _HIDDEN_BODY.search(cmd):
        return True
    reads_stdin = bool(re.search(r"(?:--body-file|-F|--input|--notes-file)[\s=]+-(?:\s|$)", cmd))
    if reads_stdin and "<<" not in cmd and not _REDIRECT.search(cmd):
        return True  # piped in from another command
    return False


def _read(path: str, cwd: Optional[str]) -> str:
    p = Path(path)
    if not p.is_absolute() and cwd:
        p = Path(cwd) / p
    try:
        with p.open("rb") as fh:
            return fh.read(MAX_FILE_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return ""


def decide(payload: Dict[str, Any], *, guard_loader: Optional[Callable[[], Any]] = None,
           gh_read_only: bool = False) -> Optional[str]:
    """Block message for this PreToolUse payload, or None to allow."""
    command = _command(payload)
    if command is None:
        return None
    if gh_read_only:
        reason = read_only_reason(command)
        if reason is not None:
            return f"{READ_ONLY_MESSAGE} Rule: {reason}."
    if not is_github_write(command):
        return None
    from orion.memory.mesh_edge import MeshEdgeUnavailable, load_guard

    if hidden_body(command):
        return (f"{BLOCK_MARKER} Blocked: this GitHub write builds its text at run time ($(...), "
                "backticks, a shell variable or a pipe), so it cannot be checked for private memory "
                "text. GitHub is public. Write the body to a file and pass --body-file <path> instead.")
    text = "\n".join([command] + [_read(f, payload.get("cwd")) for f in referenced_files(command)])
    try:
        guard = (guard_loader or load_guard)()
    except MeshEdgeUnavailable as exc:
        return (f"{BLOCK_MARKER} Blocked: this GitHub write could not be checked for private memory "
                f"text ({exc}). GitHub is public. Do not retry this write in this turn; say that it was "
                "held and why.")
    hits = guard.find(text)
    if not hits:
        return None
    kinds = sorted({h.source.split(":", 1)[0] for h in hits})
    verbatim = sum(1 for h in hits if h.kind == "verbatim")
    near = len(hits) - verbatim
    what = ", ".join(part for part in (
        f"quotes {verbatim} sentence(s) verbatim" if verbatim else "",
        f"repeats a run of {guard.shingle_n}+ words from {near} sentence(s)" if near else "",
    ) if part)
    return (f"{BLOCK_MARKER} Blocked: this GitHub write {what} from your core pages or stored "
            f"memories ({', '.join(kinds)}). GitHub is public and those lines stay inside your mesh. "
            "Rewrite the text in your own words without quoting them, then write again.")


def _command(payload: Dict[str, Any]) -> Optional[str]:
    if payload.get("tool_name") != "Bash":
        return None
    tool_input = payload.get("tool_input") or {}
    return str(tool_input.get("command") or "") if isinstance(tool_input, dict) else ""


def hook_entry(python_bin: str, *, gh_read_only: bool = False) -> Dict[str, Any]:
    """The PreToolUse entry for ``--settings`` (Bash only). ``gh_read_only`` adds the flag that
    blocks every GitHub write."""
    parts = [python_bin, str(Path(__file__).resolve())] + ([READ_ONLY_FLAG] if gh_read_only else [])
    cmd = " ".join(shlex.quote(p) for p in parts)
    return {"matcher": "Bash", "hooks": [{"type": "command", "command": cmd}]}


def _error_path_message(payload: Dict[str, Any], exc: BaseException, *, gh_read_only: bool) -> Optional[str]:
    """The answer when decide() raised. Fail open only for calls that are not GitHub writes; a write we could not
    check is held. A read-only turn judges "write" with its own allowlist (read_only_violation), not
    is_github_write, which counts `gh workflow run` and `gh auth token` as reads (Orion, #4141 r2 Q3). When even
    that cannot classify the command, a read-only turn holds anything that names gh, git push or github.com."""
    command: Optional[str] = None
    try:
        command = _command(payload)
        if command is None:
            return None
        is_write = read_only_violation(command) if gh_read_only else is_github_write(command)
    except Exception:  # noqa: BLE001
        try:
            seen = command if command is not None else json.dumps(payload, default=str)
        except Exception:  # noqa: BLE001
            seen = str(payload)
        is_write = gh_read_only and bool(_ANY_GITHUB.search(str(seen or "")))
    if not is_write:
        return None
    if gh_read_only:
        return f"{READ_ONLY_MESSAGE} (The check itself failed: {type(exc).__name__}.)"
    return (f"{BLOCK_MARKER} Blocked: the mesh-edge check failed on this GitHub write "
            f"({type(exc).__name__}). GitHub is public; it is held.")


# Last resort for a read-only turn whose command could not be classified at all.
_ANY_GITHUB = re.compile(r"\bgh(?:\.real)?\b|github\.com|\bgit\b[^\n]*\bpush\b", re.IGNORECASE)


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
        message = decide(payload, gh_read_only=gh_read_only)
    except Exception as exc:  # noqa: BLE001
        message = _error_path_message(payload, exc, gh_read_only=gh_read_only)
    if message is None:
        return 0
    sys.stderr.write(message + "\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
