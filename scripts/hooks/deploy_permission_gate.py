#!/usr/bin/env python3
"""Claude Code PreToolUse hook: no deploy without Juniper's yes.

Juniper, 2026-12-15: Claude sessions restarted live services, and ran "git pull" on main (which
rebuilds services), without asking. Written rules did not stop it. This hook does.

What happens when a session runs a command that deploys, restarts or stops a live service:
  1. Without ORION_DEPLOY_ASK="<what this does>" in front, the command is refused, and Claude is
     told to say in plain words what will be interrupted.
  2. With it, Juniper gets a yes/no prompt, in every permission mode. The prompt shows Claude's
     sentence, what this hook worked out by itself (for a pull: which services it would rebuild),
     and the command. ORION_DEPLOY_ASK never grants anything. Only her answer does.
  3. A run nobody is watching (claude -p) has no one to answer, so it is refused.

Second layer: scripts/safe_docker_build.sh and scripts/rebuild_services_from_git_diff.sh refuse
inside a Claude session (CLAUDECODE set) when ORION_DEPLOY_ASK is missing. That catches a deploy
hidden where this hook cannot read it, such as a Python program that calls them.

Install: python3 scripts/install_deploy_permission_gate.py (copies this file to ~/.claude/hooks and
registers it in the USER settings, so sessions in old worktrees are covered too).

Known gaps, disclosed:
  - It reads command text. Raw docker or ssh calls built inside a program it does not read get past.
    This stops a session that deploys without thinking, not one that sets out to evade it.
  - A shell alias or a git alias for pull is not resolved.
  - Claude sessions on another host need the installer run there. Commands sent over ssh from this
    host are covered.
Must stay stdlib-only and self-contained: the installed copy runs outside the repo.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

ASK_VAR = "ORION_DEPLOY_ASK"
MIN_ASK_CHARS = 15
MAX_DEPTH = 4
MAX_SCRIPT_BYTES = 200_000

SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "time"}
# wrapper -> (flags that take a value, positional words before the real command)
WRAPPERS = {
    "sudo": ({"-u", "-g", "-h", "-p", "-C", "-D"}, 0), "timeout": ({"-s", "-k", "--signal", "--kill-after"}, 1),
    "env": ({"-u", "-C", "--unset", "--chdir"}, 0), "nice": ({"-n"}, 0), "ionice": ({"-c", "-n", "-p"}, 0),
    "nohup": (set(), 0), "setsid": (set(), 0), "stdbuf": ({"-i", "-o", "-e"}, 0), "command": (set(), 0),
    "exec": ({"-a"}, 0), "builtin": (set(), 0), "rtk": (set(), 0), "proxy": (set(), 0),
    "flock": ({"-w", "-E", "--timeout"}, 1),
    "xargs": ({"-I", "-n", "-P", "-L", "-d", "-a", "-s", "-E"}, 0), "watch": ({"-n", "--interval"}, 0),
}
SSH_VALUE_FLAGS = set("-b -c -D -E -e -F -I -i -J -L -l -m -O -o -p -Q -R -S -W -w".split())
DOCKER_VALUE_FLAGS = {"-H", "--host", "-c", "--context", "--config", "-l", "--log-level"}
COMPOSE_VALUE_FLAGS = {"-f", "--file", "-p", "--project-name", "--env-file", "--profile",
                       "--project-directory", "--ansi", "--progress", "--parallel"}
COMPOSE_VERBS = {"up", "restart", "start", "stop", "down", "kill", "rm", "create", "pause", "unpause", "scale", "watch"}
CONTAINER_VERBS = {"restart", "start", "stop", "kill", "rm", "remove", "update", "pause", "unpause", "rename"}
SYSTEMCTL_VERBS = {"restart", "start", "stop", "reload", "try-restart", "reload-or-restart", "kill"}
MAKE_WORDS = {"up", "deploy", "redeploy", "restart", "recreate", "rebuild", "down", "stop", "start", "recover"}
MAKE_SAFE_WORDS = {"check", "test", "status", "eval", "dry", "list"}
BRINGUP_RE = re.compile(r"container-bringup|compose_service_bringup")
PROGRAM_CALLS = re.compile(r"subprocess|os\.system|Popen|execSync|execFile|spawn|child_process")
PROGRAM_DEPLOY = re.compile(
    r"safe_docker_build[^\n]{0,160}\b(?:up|restart|stop|down)\b|rebuild_services_from_git_diff"
    r"|\bdocker(?:-compose)?\b[^\n;]{0,160}?['\"\s](?:up|restart|stop|start|kill|down|rm)['\"\s,\])]"
    r"|\bgit\b[^\n;]{0,120}?['\"\s]pull\b"
)
FALLBACK = re.compile(r"\bgit\b[^\n]*\bpull\b|\bdocker\b[^\n]*\b(?:up|restart|stop|down|kill)\b"
                      r"|safe_docker_build|rebuild_services_from_git_diff")


# --- a small shell reader -------------------------------------------------------------------------

class Stmt:
    """One simple command: its words, the operator after it, its heredoc bodies and its $(...) parts."""

    def __init__(self) -> None:
        self.words: list[str] = []
        self.op = ""
        self.bodies: list[str] = []
        self.subs: list[str] = []


def _close_paren(text: str, i: int) -> int:
    """Index of the ")" that closes an already-open "(", quotes respected; len(text) if none."""
    depth, quote = 1, ""
    while i < len(text):
        c = text[i]
        if c == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            if c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return len(text)


def parse(text: str) -> list[Stmt]:
    out: list[Stmt] = []
    stmt = Stmt()
    cur: str | None = None
    skip_word = False          # the next word is a redirect target
    pending: list[tuple[str, bool, Stmt]] = []
    want_heredoc: bool | None = None
    i, n = 0, len(text)

    def end_word() -> None:
        nonlocal cur, skip_word, want_heredoc
        if cur is None:
            return
        if want_heredoc is not None:
            pending.append((cur, want_heredoc, stmt))
            want_heredoc = None
        elif skip_word:
            skip_word = False
        else:
            stmt.words.append(cur)
        cur = None

    def end_stmt(op: str) -> None:
        nonlocal stmt
        end_word()
        stmt.op = op
        out.append(stmt)
        stmt = Stmt()

    while i < n:
        c = text[i]
        if c == "\\":
            if text[i + 1:i + 2] != "\n":
                cur = (cur or "") + text[i + 1:i + 2]
            i += 2
        elif c == "'":
            j = text.find("'", i + 1)
            j = n if j < 0 else j
            cur = (cur or "") + text[i + 1:j]
            i = j + 1
        elif c == '"':
            cur, i = cur or "", i + 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    if text[i + 1] != "\n":
                        cur += text[i + 1] if text[i + 1] in '"\\$`' else text[i:i + 2]
                    i += 2
                elif text.startswith("$(", i):
                    j = _close_paren(text, i + 2)
                    stmt.subs.append(text[i + 2:j])
                    cur += text[i:j + 1]
                    i = j + 1
                elif text[i] == "`":
                    j = text.find("`", i + 1)
                    j = n if j < 0 else j
                    stmt.subs.append(text[i + 1:j])
                    cur += "$(" + text[i + 1:j] + ")"
                    i = j + 1
                else:
                    cur += text[i]
                    i += 1
            i += 1
        elif text.startswith("$(", i) or text.startswith("<(", i) or text.startswith(">(", i):
            j = _close_paren(text, i + 2)
            stmt.subs.append(text[i + 2:j])
            cur = (cur or "") + "$(" + text[i + 2:j] + ")"
            i = j + 1
        elif c == "`":
            j = text.find("`", i + 1)
            j = n if j < 0 else j
            stmt.subs.append(text[i + 1:j])
            cur = (cur or "") + "$(" + text[i + 1:j] + ")"
            i = j + 1
        elif c == "#" and cur is None:
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif c in " \t\r":
            end_word()
            i += 1
        elif c == ">" or text.startswith("&>", i):
            if cur is not None and cur.isdigit():
                cur = None
            end_word()
            i += 2 if c == "&" else 1
            while i < n and text[i] in ">&|":
                i += 1
            skip_word = True
        elif c == "<":
            if cur is not None and cur.isdigit():
                cur = None
            end_word()
            if text.startswith("<<<", i):      # a here-string is the command's input
                i += 3
                while i < n and text[i] in " \t":
                    i += 1
                line_end = text.find("\n", i)
                stmt.bodies.append(text[i:n if line_end < 0 else line_end].strip("'\" "))
                skip_word = True
            elif text.startswith("<<", i):
                strip = text.startswith("<<-", i)
                want_heredoc = strip
                i += 3 if strip else 2
            else:
                i += 1
                if text[i:i + 1] == "&":
                    i += 1
                skip_word = True
        elif c == "\n":
            end_stmt("\n")
            i += 1
            for tag, strip, owner in pending:
                body: list[str] = []
                while i < n:
                    j = text.find("\n", i)
                    j = n if j < 0 else j
                    line = text[i:j]
                    i = j + 1
                    if (line.lstrip("\t") if strip else line) == tag:
                        break
                    body.append(line)
                owner.bodies.append("\n".join(body))
            pending = []
        elif c in ";&|()":
            j = i + 1
            if c in "&|;" and text[j:j + 1] == c:
                j += 1
            elif c == "|" and text[j:j + 1] == "&":
                j += 1
            end_stmt("|" if text[i:j] == "|&" else text[i:j])
            i = j
        else:
            cur = (cur or "") + c
            i += 1
    end_stmt("")
    return out


# --- what a command would do ------------------------------------------------------------------------

class Ctx:
    def __init__(self, cwd: str) -> None:
        self.cwd: str | None = cwd     # None = cannot tell
        self.vars: dict[str, str] = {}
        self.remote = ""               # host name when the command runs over ssh
        self.asked = False             # ORION_DEPLOY_ASK reaches this command
        self.ask_text = ""
        self.preflight = False         # safe_docker_build.sh only runs its checks
        self.depth = 0

    def child(self) -> "Ctx":
        c = Ctx(self.cwd or "")
        c.cwd, c.vars, c.remote = self.cwd, dict(self.vars), self.remote
        c.asked, c.ask_text, c.depth = self.asked, self.ask_text, self.depth + 1
        c.preflight = self.preflight
        return c


class Finding:
    def __init__(self, what: str, ctx: Ctx, pull_dir: str | None = None) -> None:
        self.what = what + (f" on {ctx.remote}" if ctx.remote else "")
        self.asked, self.ask_text, self.pull_dir = ctx.asked, ctx.ask_text, pull_dir


def _run(args: list[str], timeout: float, cwd: str | None = None) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except Exception:
        return None


_VAR = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")


def _expand(word: str, ctx: Ctx) -> str:
    def value(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        if name in ctx.vars:
            return ctx.vars[name]
        return m.group(0) if ctx.remote else os.environ.get(name, m.group(0))
    return _VAR.sub(value, word)


def _unknown(word: str) -> bool:
    return "$" in word


def _resolve(path: str, ctx: Ctx) -> str | None:
    if _unknown(path):
        return None
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        if ctx.cwd is None:
            return None
        path = os.path.join(ctx.cwd, path)
    return os.path.normpath(path)


def deploying_checkout(directory: str) -> str | None:
    """Top of the checkout whose post-merge hook rebuilds services, when directory is inside it.
    A linked worktree does not carry the marker file, so pulling or merging there deploys nothing."""
    proc = _run(["git", "-C", directory, "rev-parse", "--show-toplevel"], 5)
    if proc is None or proc.returncode != 0:
        return None
    top = proc.stdout.strip()
    if os.path.exists(os.path.join(top, ".orion", "post-merge-rebuild-enabled")):
        return top
    return top if os.environ.get("ORION_POST_MERGE_REBUILD") == "1" else None


def _skip_flags(words: list[str], value_flags: set[str]) -> tuple[list[str], list[str]]:
    """(flags with their values, the rest) -- stops at the first word that is not a flag."""
    i = 0
    while i < len(words) and words[i].startswith("-") and words[i] != "-":
        if words[i] == "--":
            return words[:i], words[i + 1:]
        i += 2 if words[i] in value_flags else 1
    return words[:i], words[i:]


def _git(args: list[str], ctx: Ctx) -> list[Finding]:
    directory: str | None = ctx.cwd
    i = 0
    while i < len(args) and args[i].startswith("-"):
        if args[i] == "-C" and i + 1 < len(args):
            directory = _resolve(args[i + 1], ctx)
        i += 2 if args[i] in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"} else 1
    if i >= len(args) or args[i] not in {"pull", "merge"}:
        return []
    sub, rest = args[i], args[i + 1:]
    if {"--abort", "--quit", "--help", "-h", "--dry-run"} & set(rest):
        return []
    if ctx.remote:
        return [Finding(f"runs git {sub}, which can rebuild services,", ctx)]
    if directory is None:
        # A merge in a directory we cannot read is nearly always a worktree; the deploy scripts
        # refuse if it is not.
        return [Finding("runs git pull in a directory this check cannot read", ctx)] if sub == "pull" else []
    top = deploying_checkout(directory)
    if not top:
        return []
    return [Finding(f"runs git {sub} in the live checkout ({top}), which rebuilds and restarts services", ctx, top)]


def _is_service_container(name: str) -> bool:
    """True when docker compose made this container. Claude's own throwaway test containers were
    not, and a name that does not exist restarts nothing. No answer from docker counts as yes."""
    proc = _run(["docker", "inspect", "-f", '{{index .Config.Labels "com.docker.compose.project"}}', name], 5)
    if proc is None:
        return True
    if proc.returncode != 0:
        return "no such" not in (proc.stdout + proc.stderr).lower()
    return bool(proc.stdout.strip().replace("<no value>", ""))


def _docker(args: list[str], ctx: Ctx, via_xargs: bool) -> list[Finding]:
    flags, rest = _skip_flags(args, DOCKER_VALUE_FLAGS)
    other_host = any(f.startswith(("-H", "--host", "-c", "--context")) and not f.startswith("--config") for f in flags)
    if not rest:
        return []
    if rest[0] == "compose":
        return _compose(rest[1:], ctx)
    if rest[0] == "container":
        rest = rest[1:]
    if not rest:
        return []
    verb, tail = rest[0], rest[1:]
    if verb == "run":
        joined = " ".join(tail)
        if "--rm" in tail:             # a throwaway, such as a test database
            return []
        if re.search(r"--name[= ]orion-", joined) or re.search(r"--restart[= ](?!no\b)", joined):
            return [Finding("starts a long-running service container by hand", ctx)]
        return []
    if verb not in CONTAINER_VERBS:
        return []
    names = [w for w in tail if not w.startswith("-")]
    if ctx.remote or other_host or via_xargs or any(_unknown(w) for w in names):
        hit = names
    else:
        hit = [w for w in names if _is_service_container(w)]
    if not hit and not via_xargs:
        return []
    return [Finding(f"runs docker {verb} on {', '.join(hit) or 'a list of containers'}", ctx)]


def _compose(args: list[str], ctx: Ctx) -> list[Finding]:
    flags, rest = _skip_flags(args, COMPOSE_VALUE_FLAGS)
    if not rest or rest[0] not in COMPOSE_VERBS or "--dry-run" in flags + rest or "--help" in rest:
        return []
    files = [flags[i + 1] for i, f in enumerate(flags[:-1]) if f in {"-f", "--file"}]
    names = [w for w in rest[1:] if not w.startswith("-")]
    target = ", ".join(names or files or [ctx.cwd or "a compose file"])
    return [Finding(f"runs docker compose {rest[0]} for {target}", ctx)]


def _script(path: str, args: list[str], ctx: Ctx, kind: str) -> list[Finding]:
    """A script run by path. The two deploy scripts are known by name; others are read."""
    name = os.path.basename(path)
    if name == "safe_docker_build.sh":
        verb = next((a for a in args[1:] if a in COMPOSE_VERBS), None)
        if verb is None or ctx.preflight:
            return []
        doing = {"up": "deploys (rebuilds or restarts)"}.get(verb, f"runs '{verb}' on")
        return [Finding(f"{doing} {args[0]}", ctx)]
    if name == "rebuild_services_from_git_diff.sh":
        if {"--dry-run", "--list-only", "-h", "--help"} & set(args):
            return []
        return [Finding("rebuilds and restarts services (the post-pull deploy run)", ctx)]
    if name == "install_deploy_permission_gate.py" and "--remove" in args:
        return [Finding("turns off the check that asks you before a deploy", ctx)]
    full = None if ctx.remote else _resolve(path, ctx)
    if not full or ctx.depth >= MAX_DEPTH or not os.path.isfile(full):
        return []
    try:
        if os.path.getsize(full) > MAX_SCRIPT_BYTES:
            return []
        with open(full, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    if kind == "program":
        # Repo programs mention docker in comments and messages; only read throwaway ones.
        return _program(text, ctx) if full.startswith(("/tmp/", "/var/tmp/")) else []
    first = text.split("\n", 1)[0]
    if kind == "path" and not (name.endswith(".sh") or re.match(r"#!.*\b(?:ba|z|da|k)?sh\b", first)):
        if re.match(r"#!.*\b(?:python|node)", first) and full.startswith(("/tmp/", "/var/tmp/")):
            return _program(text, ctx)
        return []
    inner = ctx.child()
    inner.vars.update({str(i + 1): a for i, a in enumerate(args)})
    return [Finding(f"{f.what} (inside {name})", inner, f.pull_dir) for f in scan(text, inner)]


def _program(text: str, ctx: Ctx) -> list[Finding]:
    if PROGRAM_CALLS.search(text) and PROGRAM_DEPLOY.search(text):
        return [Finding("runs a program that calls a deploy, restart or pull command", ctx)]
    return []


def _command(words: list[str], stmt: Stmt, piped: list[str], ctx: Ctx) -> list[Finding]:
    """One command, wrappers peeled off. piped = text another command feeds it."""
    via_xargs = False
    while words:
        head = os.path.basename(words[0])
        if head in KEYWORDS:
            words = words[1:]
        elif re.match(r"[A-Za-z_]\w*=", words[0]):     # after env / sudo
            _assign(words[0], ctx, exported=True)
            words = words[1:]
        elif head in WRAPPERS:
            value_flags, positional = WRAPPERS[head]
            via_xargs = via_xargs or head == "xargs"
            _, words = _skip_flags(words[1:], value_flags)
            words = words[positional:]
            if len(words) >= 2 and words[0] == "-c":    # flock FILE -c 'command'
                words = ["sh"] + words
        else:
            break
    if not words:
        return []
    head, args = os.path.basename(words[0]), words[1:]
    inputs = stmt.bodies + piped

    if head == "cd":
        target = [a for a in args if not a.startswith("-")]
        ctx.cwd = _resolve(target[0], ctx) if target else os.path.expanduser("~")
        return []
    if head == "git":
        return _git(args, ctx)
    if head == "docker":
        return _docker(args, ctx, via_xargs)
    if head == "docker-compose":
        return _compose(args, ctx)
    if head == "eval":
        return scan(" ".join(args), ctx.child())
    if head in {"source", "."} and args:
        return _script(args[0], args[1:], ctx, "shell")
    if head in SHELLS:
        for i, a in enumerate(args):
            if re.fullmatch(r"-[a-z]*c", a) and i + 1 < len(args):
                return scan(args[i + 1], ctx.child())
        flags, rest = _skip_flags(args, {"-o", "+o"})
        if "-n" in flags:              # syntax check, runs nothing
            return []
        if rest:
            return _script(rest[0], rest[1:], ctx, "shell")
        return [f for text in inputs for f in scan(text, ctx.child())]
    if head == "ssh":
        _, rest = _skip_flags(args, SSH_VALUE_FLAGS)
        if not rest:
            return []
        inner = ctx.child()
        inner.remote, inner.cwd, inner.vars = rest[0], None, {}
        _, rest = _skip_flags(rest[1:], SSH_VALUE_FLAGS)
        texts = [" ".join(rest)] if rest else inputs
        if rest and os.path.basename((texts[0].split() or [""])[0]) in SHELLS:
            texts = texts + inputs
        return [f for text in texts for f in scan(text, inner)]
    if head == "tmux":
        inner = ctx.child()
        inner.cwd = None
        found = [f for a in args if " " in a for f in scan(a, inner)]
        typed = next((i for i, a in enumerate(args) if a in {"send-keys", "send"}), None)
        if not found and typed is not None:
            _, keys = _skip_flags(args[typed + 1:], {"-t", "-N"})
            found = scan(" ".join(k for k in keys if k not in {"Enter", "C-m"}), inner)
        return found
    if re.fullmatch(r"python[\d.]*|node|perl|ruby", head):
        for i, a in enumerate(args):
            if a in {"-c", "-e"} and i + 1 < len(args):
                return _program(args[i + 1], ctx)
        _, rest = _skip_flags(args, {"-W", "-X"})
        if rest and rest[0] != "-":
            return _script(rest[0], rest[1:], ctx, "program")
        return [f for text in inputs for f in _program(text, ctx)]
    if head in {"make", "gmake"}:
        if {"-n", "--dry-run", "--just-print"} & set(args):
            return []
        for a in args:
            parts = set(re.split(r"[-_]", a))
            if not a.startswith("-") and "=" not in a and "/" not in a and parts & MAKE_WORDS and not parts & MAKE_SAFE_WORDS:
                return [Finding(f"runs make {a}", ctx)]
        return []
    if head == "systemctl":
        rest = [a for a in args if not a.startswith("-")]
        if rest and rest[0] in SYSTEMCTL_VERBS:
            return [Finding(f"runs systemctl {' '.join(rest)}", ctx)]
        return []
    if head in {"curl", "wget", "http"}:
        if any(BRINGUP_RE.search(a) for a in args):
            return [Finding("asks Hub to rebuild and start a service", ctx)]
        return []
    if "/" in words[0]:
        return _script(words[0], args, ctx, "path")
    return []


def _assign(word: str, ctx: Ctx, exported: bool) -> None:
    name, value = word.split("=", 1)
    if name == ASK_VAR:
        if exported:
            ctx.asked, ctx.ask_text = bool(value.strip()), value.strip()
    elif name == "ORION_SAFE_BUILD_PREFLIGHT_ONLY":
        if exported:
            ctx.preflight = value == "1"
    else:
        ctx.vars[name] = value


def scan(text: str, ctx: Ctx) -> list[Finding]:
    if ctx.depth > MAX_DEPTH:
        return []
    found: list[Finding] = []
    saved: list[str | None] = []
    piped: list[str] = []
    for stmt in parse(text):
        for sub in stmt.subs:
            found += scan(sub, ctx.child())
        words = [_expand(w, ctx) for w in stmt.words]
        prefix = 0
        while prefix < len(words) and (words[prefix] in KEYWORDS or re.match(r"[A-Za-z_]\w*=", words[prefix])):
            prefix += 1
        assigns = [w for w in words[:prefix] if "=" in w]
        rest = words[prefix:]
        if rest and " " in rest[0] and stmt.words[prefix].startswith("$"):   # CMD="docker compose"; $CMD up
            rest = rest[0].split() + rest[1:]
        if rest and rest[0] == "export":
            for w in rest[1:]:
                if "=" in w:
                    _assign(w, ctx, exported=True)
        elif not rest:
            for w in assigns:
                _assign(w, ctx, exported=False)
        else:
            before = ctx.asked, ctx.ask_text, ctx.preflight
            for w in assigns:
                if w.startswith((ASK_VAR + "=", "ORION_SAFE_BUILD_PREFLIGHT_ONLY=")):
                    _assign(w, ctx, exported=True)
            found += _command(rest, stmt, piped, ctx)
            ctx.asked, ctx.ask_text, ctx.preflight = before
        piped = [" ".join(rest[1:])] + stmt.bodies if stmt.op == "|" and rest else []
        if stmt.op == "(":
            saved.append(ctx.cwd)
        elif stmt.op == ")" and saved:
            ctx.cwd = saved.pop()
    return found


# --- what Juniper and Claude are told -------------------------------------------------------------------

def pull_preview(top: str) -> str:
    """Which services a pull of main would rebuild, worked out here and not taken from Claude."""
    _run(["git", "-C", top, "fetch", "--quiet", "origin", "main"], 10)
    count = _run(["git", "-C", top, "rev-list", "--count", "HEAD..origin/main"], 5)
    diff = _run(["git", "-C", top, "diff", "--name-only", "HEAD...origin/main"], 5)
    if not count or not diff or count.returncode or diff.returncode:
        return "Could not work out which services this would rebuild."
    paths = diff.stdout.split()
    services: list[str] = []
    if paths:
        plan = _run([sys.executable, os.path.join(top, "scripts", "rebuild_affected_services.py"),
                     "--list-only", "--paths", *paths[:3000]], 20, cwd=top)
        if not plan or plan.returncode:
            return f"{count.stdout.strip()} new commits. Could not work out which services this would rebuild."
        services = plan.stdout.split()
    try:
        with open(os.path.expanduser("~/.orion/post_pull_deployed_head"), encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("pending="):
                    services += [s for s in line[len("pending="):].split() if s not in services]
    except OSError:
        pass
    return (f"{count.stdout.strip()} new commits. Services it would rebuild: "
            f"{', '.join(services) if services else 'none found'}.")


def decide(command: str, cwd: str) -> tuple[str, str] | None:
    found = scan(command, Ctx(cwd))
    if not found:
        return None
    whats = list(dict.fromkeys(f.what for f in found))
    missing = [f for f in found if not f.asked or len(f.ask_text) < MIN_ASK_CHARS]
    if missing:
        return "deny", (
            f"[deploy-permission] Not run. This command {'; and '.join(whats)}. Only Juniper can approve that.\n"
            "First tell Juniper in plain words: which services, what stops working meanwhile, and for how long. "
            f"Then run it with {ASK_VAR}=\"<that, in one sentence>\" directly in front of the deploying command "
            f"(example: cd /repo && {ASK_VAR}=\"Restarts Hub. Chat is down about a minute.\" git pull). "
            "Juniper then gets a yes/no prompt. The variable approves nothing by itself. "
            "A setting change Juniper approved does not cover the restart it needs. Do not look for another way to run it. "
            "If nobody is at the keyboard, leave it undone and say so."
        )
    lines = ["DEPLOY: Claude needs your yes."]
    lines += [f"Claude says: {t}" for t in dict.fromkeys(f.ask_text for f in found)]
    lines += [f"This command {w}." for w in whats]
    lines += [pull_preview(top) for top in dict.fromkeys(f.pull_dir for f in found if f.pull_dir)]
    lines.append("Yes runs it once. No changes nothing.")
    return "ask", "\n".join(lines)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
        command = str((payload.get("tool_input") or {}).get("command") or "")
        cwd = str(payload.get("cwd") or os.getcwd())
    except Exception:
        return
    if not command.strip():
        return
    try:
        result = decide(command, cwd)
    except Exception as exc:      # a bug here must not block ordinary work, nor wave a deploy through
        if not FALLBACK.search(command):
            return
        result = "ask", f"DEPLOY: the deploy check broke ({type(exc).__name__}) and this command may deploy. Run it?"
    if result is None:
        return
    decision, reason = result
    sys.stdout.write(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": decision, "permissionDecisionReason": reason,
    }}, ensure_ascii=False))


if __name__ == "__main__":
    main()
