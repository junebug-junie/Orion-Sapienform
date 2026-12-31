#!/usr/bin/env python3
"""Claude Code PreToolUse hook: no deploy without Juniper's yes.

Juniper, 2026-12-15: Claude sessions restarted live services, and ran "git pull" on main (which
rebuilds services), without asking. Written rules did not stop it. This hook does.

What happens when a session runs a command that deploys, restarts or stops a live service:
  1. Without ORION_DEPLOY_ASK="<what this does>" in front, the command is refused, and Claude is
     told to say in plain words what will be interrupted.
  2. With it, Juniper gets a yes/no prompt. Seen live in auto mode (issue #5145). In
     bypassPermissions mode the command is refused, because a prompt is not certain there. Claude Code
     documents that dontAsk mode refuses what would prompt; not tried here. The prompt shows Claude's
     sentence, what this hook worked out by itself (for a pull: which services it would rebuild),
     and the command. ORION_DEPLOY_ASK never grants anything. Only her answer does.
  3. A run nobody is watching (claude -p) has no one to answer, so it is refused.

Second layer: scripts/safe_docker_build.sh and scripts/rebuild_services_from_git_diff.sh refuse
inside a Claude session (CLAUDECODE set) when ORION_DEPLOY_ASK is missing. That catches a deploy
hidden where this hook cannot read it, such as a Python program that calls them. They also refuse when
this hook is not registered for the account, because then ORION_DEPLOY_ASK was set and nobody asked.

Every decision is one line in ~/.orion/deploy_permission.jsonl (see record()).

Install: python3 scripts/install_deploy_permission_gate.py (copies this file to ~/.claude/hooks and
registers it in the USER settings, so sessions in old worktrees are covered too).

It covers Bash, Monitor and the context-mode MCP tools that run commands. Another MCP server that runs
commands needs its tool added to MATCHER in the installer and to command_text() here.
check_rebuild_log.py reports, at session start, a deploy by a Claude session that has no yes in this log.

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
import shlex
import subprocess
import sys
import time

ASK_VAR = "ORION_DEPLOY_ASK"
MIN_ASK_CHARS = 15
MAX_DEPTH = 4
MAX_SCRIPT_BYTES = 200_000
MIN_ASK_WORDS = 4
DECIDE_SECONDS = 60        # all git, docker and planner calls together; the hook is registered with 90
SCAN_SECONDS = 25          # past this the answer is "ask": a hook that times out would let the command run

SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "time"}
# wrapper -> (flags that take a value, positional words before the real command)
WRAPPERS = {
    "sudo": ({"-u", "-g", "-h", "-p", "-C", "-D"}, 0), "timeout": ({"-s", "-k", "--signal", "--kill-after"}, 1),
    "env": ({"-u", "-C", "--unset", "--chdir"}, 0), "nice": ({"-n"}, 0), "ionice": ({"-c", "-n", "-p"}, 0),
    "nohup": (set(), 0), "setsid": (set(), 0), "stdbuf": ({"-i", "-o", "-e"}, 0), "command": (set(), 0),
    "exec": ({"-a"}, 0), "builtin": (set(), 0), "rtk": (set(), 0), "proxy": (set(), 0),
    "flock": ({"-w", "-E", "--timeout"}, 1), "uv": ({"--with", "--python", "-p"}, 1),     # uv run <command>
    "xargs": ({"-I", "-n", "-P", "-L", "-d", "-a", "-s", "-E"}, 0), "watch": ({"-n", "--interval"}, 0),
}
SSH_VALUE_FLAGS = set("-b -c -D -E -e -F -I -i -J -L -l -m -O -o -p -Q -R -S -W -w".split())
DOCKER_VALUE_FLAGS = {"-H", "--host", "-c", "--context", "--config", "-l", "--log-level"}
COMPOSE_VALUE_FLAGS = {"-f", "--file", "-p", "--project-name", "--env-file", "--profile",
                       "--project-directory", "--workdir", "--ansi", "--progress", "--parallel"}
COMPOSE_VERBS = {"up", "restart", "start", "stop", "down", "kill", "rm", "create", "pause", "unpause", "scale", "watch"}
CONTAINER_VERBS = {"restart", "start", "stop", "kill", "rm", "remove", "update", "pause", "unpause", "rename"}
SYSTEMCTL_VERBS = {"restart", "start", "stop", "reload", "try-restart", "reload-or-restart", "kill"}
MAKE_WORDS = {"up", "deploy", "redeploy", "restart", "recreate", "rebuild", "down", "stop", "start", "recover"}
MAKE_SAFE_WORDS = {"check", "test", "status", "eval", "dry", "list"}
BRINGUP_RE = re.compile(r"container-bringup|compose_service_bringup")
PROGRAM_CALLS = re.compile(r"subprocess|os\.system|Popen|execSync|execFile|spawn|child_process|\bsystem\s*\(|shell_exec")
# A command inside a Python or Node program: a string handed to a run-like call, or a list of words.
PROGRAM_STRING = re.compile(r"(?:system|run|Popen|call|check_output|getoutput|exec\w*|spawn\w*)\(\s*[rbf]{0,2}(['\"`])(.+?)\1")
PROGRAM_LIST = re.compile(r"\[([^\[\]]{3,600})\]")
PROGRAM_WORD = re.compile(r"[rbf]{0,2}'([^'\n]*)'|[rbf]{0,2}\"([^\"\n]*)\"|([A-Za-z_]\w*)")
THROWAWAY = re.compile(r"pgtest|throwaway|scratch|(?:^|[-_=])test(?:[-_]|\b)")
FALLBACK = re.compile(r"\bgit\b[^\n]*\bpull\b|\bdocker\b[^\n]*\b(?:up|restart|start|stop|down|kill|rm)\b"
                      r"|safe_docker_build|rebuild_services_from_git_diff|apply_orion_readonly_grant[^\n]*--ask-juniper")


# --- a small shell reader -------------------------------------------------------------------------

class Stmt:
    """One simple command: its words, the operator after it, its heredoc bodies and its $(...) parts."""

    def __init__(self) -> None:
        self.words: list[str] = []
        self.op = ""
        self.bodies: list[str] = []
        self.subs: list[str] = []
        self.infile = ""       # < file
        self.outfile = ""      # > file


class Unclosed(Exception):
    """A quote or bracket never closes, so the rest of the text cannot be read as commands."""


class OutOfTime(Exception):
    pass


_HEREDOC = re.compile(r"<<(-?)[ \t]*(['\"]?)([\w.]+)\2")


def _close_paren(text: str, i: int) -> int:
    """Index of the ")" that closes an already-open "(". Quotes, comments and heredoc bodies are
    skipped: an apostrophe in a commit message written with <<'EOF' opens no quote."""
    depth, quote, tags = 1, "", []
    while i < len(text):
        c = text[i]
        if not quote:
            m = None if text.startswith("<<<", i) else _HEREDOC.match(text, i)
            if m:
                tags.append((m.group(3), bool(m.group(1))))
                i = m.end()
                continue
            if text.startswith("<<<", i):
                i += 3
                continue
            if c == "#" and text[i - 1] in " \t\n(;":
                i = text.find("\n", i)
                if i < 0:
                    break
                continue
            if c == "\n" and tags:
                i += 1
                for tag, strip in tags:
                    while i < len(text):
                        j = text.find("\n", i)
                        j = len(text) if j < 0 else j
                        line = text[i:j]
                        i = j + 1
                        if (line.lstrip("\t") if strip else line) == tag:
                            break
                tags = []
                continue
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
    raise Unclosed


def parse(text: str) -> list[Stmt]:
    out: list[Stmt] = []
    stmt = Stmt()
    cur: str | None = None
    skip_word = ""             # "<" or ">": the next word is a redirect target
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
            if skip_word == "<":
                stmt.infile = cur
            elif skip_word == ">":
                stmt.outfile = cur
            skip_word = ""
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
        elif text.startswith("$'", i):       # $'it\'s'
            j = i + 2
            while j < n and text[j] != "'":
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                raise Unclosed
            cur = (cur or "") + text[i + 2:j].replace("\\'", "'").replace("\\n", "\n")
            i = j + 1
        elif c == "'":
            j = text.find("'", i + 1)
            if j < 0:
                raise Unclosed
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
            if i >= n:
                raise Unclosed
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
            skip_word = ">"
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
                skip_word = "<<<"
            elif text.startswith("<<", i):
                strip = text.startswith("<<-", i)
                want_heredoc = strip
                i += 3 if strip else 2
            else:
                i += 1
                if text[i:i + 1] == "&":
                    i += 1
                skip_word = "<"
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
        self.other_docker = False      # DOCKER_HOST or DOCKER_CONTEXT points elsewhere
        self.args: list[str] = []      # "$@" inside a script
        self.files: dict[str, str] = {}    # files this command wrote: path -> text (shared)
        self.created: set[str] = set()     # containers this command made itself (shared)
        self.seen: dict[tuple, list] = {}  # scripts already read (shared)
        self.deadline = time.monotonic() + SCAN_SECONDS
        self.depth = 0

    def child(self) -> "Ctx":
        c = Ctx(self.cwd or "")
        c.cwd, c.vars, c.remote = self.cwd, dict(self.vars), self.remote
        c.asked, c.ask_text, c.depth = self.asked, self.ask_text, self.depth + 1
        c.preflight, c.other_docker, c.args = self.preflight, self.other_docker, self.args
        c.files, c.created, c.seen, c.deadline = self.files, self.created, self.seen, self.deadline
        return c


def _short_list(items: list[str]) -> str:
    return ", ".join(items[:12]) + (f" and {len(items) - 12} more" if len(items) > 12 else "")


class Finding:
    """kind: "pull", "rebuild" (the post-pull run) or "up" (one service); top: the local checkout it uses."""

    def __init__(self, what: str, ctx: Ctx, kind: str = "", top: str | None = None,
                 compose: list[str] | None = None) -> None:
        self.compose = None if ctx.remote or ctx.other_docker else compose    # compose files it acts on, here
        self.what = what + (f" on {ctx.remote}" if ctx.remote else "")
        self.asked, self.ask_text, self.kind, self.top = ctx.asked, ctx.ask_text, kind, top


_give_up_at = [float("inf")]       # every outside call shares one limit, below the registered hook timeout


def _run(args: list[str], timeout: float, cwd: str | None = None) -> subprocess.CompletedProcess | None:
    timeout = min(timeout, _give_up_at[0] - time.monotonic())
    if timeout <= 0:
        return None
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except Exception:
        return None


_VAR = re.compile(r"\$(?:\{(\w+)(?::?-([^}]*))?\}|([A-Za-z_]\w*|\d))")
_WHICH = re.compile(r"\$\((?:which|command -v|type -P) +([\w.-]+)\)")


def _expand(word: str, ctx: Ctx) -> str:
    def value(m: re.Match) -> str:
        name = m.group(1) or m.group(3)
        default = m.group(0) if m.group(2) is None else m.group(2)
        if name in ctx.vars:
            return ctx.vars[name]
        return default if ctx.remote else os.environ.get(name, default)
    return _VAR.sub(value, _WHICH.sub(lambda m: m.group(1), word))


def _unknown(word: str) -> bool:
    return "$" in word or word == "{}"       # {} is xargs' stand-in for a name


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
    A linked worktree does not carry the marker file, so pulling or merging there deploys nothing.
    Reads files and never runs git: a git that hangs must not read as "not a checkout".
    Like git, walks past a .git folder with no HEAD in it."""
    top = os.path.realpath(directory)
    while not (os.path.isfile(os.path.join(top, ".git")) or os.path.exists(os.path.join(top, ".git", "HEAD"))):
        if os.path.dirname(top) == top:
            return None
        top = os.path.dirname(top)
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


# git pull and git merge flags that take no value, so a word right after one of them stands for itself.
GIT_PLAIN_FLAGS = {"--ff", "--ff-only", "--no-ff", "--rebase", "--no-rebase", "-r", "-q", "--quiet", "-v", "--verbose", "-n",
                   "--no-edit", "--squash", "--no-commit", "--autostash", "--no-autostash", "--all", "--tags", "--prune"}
REBUILD_PLAIN_FLAGS = {"--dry-run", "--list-only"}   # rebuild_services_from_git_diff.sh's own; it refuses a flag it does not know
# The compose sets are checked against `docker compose --help` in tests/scripts/test_deploy_permission_gate.py. Help leaves out
# hidden flags; --workdir (the old name of --project-directory) is one.
# Flags after the verb that take a value. For `compose run` they end at the service name; the rest is its command.
COMPOSE_RUN_VALUE_FLAGS = {"-e", "--env", "--env-from-file", "-l", "--label", "--name", "-p", "--publish", "-u", "--user",
                           "-v", "--volume", "-w", "--workdir", "--entrypoint", "--cap-add", "--cap-drop", "--pull"}
COMPOSE_VERB_VALUE_FLAGS = {"-t", "--timeout", "--scale", "--attach", "--no-attach", "--exit-code-from", "--pull",
                            "--wait-timeout", "-s", "--signal", "--rmi"}


def _not_values(flags: list[str], value_flags: set[str]) -> list[str]:
    """``flags`` without each word that is the value of the flag before it."""
    out, i = [], 0
    while i < len(flags):
        out.append(flags[i])
        i += 2 if flags[i] in value_flags else 1
    return out


def _says(args: list[str], words: set[str], plain: set[str] = frozenset()) -> bool:
    """One of ``words`` (help, a dry run) is really asked for. Right after a flag with no "=" it may be that flag's
    value, and the command then runs (``git merge -m -h topic`` merges), so it does not count. scripts/gh_shim.sh and
    pr_draft_gate.py have the same rule (#4247). ``plain``: flags known to take no value."""
    return any(a in words and not (i and args[i - 1].startswith("-") and "=" not in args[i - 1] and args[i - 1] not in plain)
               for i, a in enumerate(args))


def _git(args: list[str], ctx: Ctx) -> list[Finding]:
    directory: str | None = ctx.cwd
    i = 0
    while i < len(args) and args[i].startswith("-"):
        flag, _, value = args[i].partition("=")
        if flag in {"-C", "--work-tree", "--git-dir"} and (value or i + 1 < len(args)):
            directory = _resolve(value or args[i + 1], ctx)
            if flag == "--git-dir" and directory and os.path.basename(directory) == ".git":
                directory = os.path.dirname(directory)
        i += 2 if args[i] in {"-C", "-c", "--git-dir", "--work-tree", "--namespace"} else 1
    if i >= len(args) or args[i] not in {"pull", "merge"}:
        return []
    sub, rest = args[i], args[i + 1:]
    if _says(rest, {"--abort", "--quit", "--help", "-h", "--dry-run"}, GIT_PLAIN_FLAGS):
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
    return [Finding(f"runs git {sub} in the live checkout ({top}), which rebuilds and restarts services", ctx, "pull", top)]


def service_containers(names: list[str]) -> list[str]:
    """The names that docker compose made. Claude's own throwaway test containers were not, and a
    name that does not exist restarts nothing. No answer from docker counts as yes for all."""
    if not names:
        return []
    proc = _run(["docker", "inspect", "-f", '{{.Name}} {{index .Config.Labels "com.docker.compose.project"}}', *names], 6)
    if proc is None or (proc.returncode != 0 and "no such" not in (proc.stdout + proc.stderr).lower()):
        return names
    rows = [line.lstrip("/").split(None, 1) for line in proc.stdout.splitlines() if line.strip()]
    return [row[0] for row in rows if len(row) == 2 and row[1] != "<no value>"]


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
    if verb == "exec":
        _, inner = _skip_flags(tail, {"-u", "--user", "-w", "--workdir", "-e", "--env", "--env-file"})
        if len(inner) > 1 and os.path.basename(inner[1]) in {"kill", "pkill", "killall", "supervisorctl", "reboot"}:
            return [Finding(f"stops a process inside {inner[0]}", ctx)]
        return []
    if verb == "run":
        joined = " ".join(tail)
        named = re.search(r"--name[= ](\S+)", joined)
        if named and not named.group(1).startswith("orion-athena"):
            ctx.created.add(named.group(1))
        if "--rm" in tail:             # a throwaway, such as a test database
            return []
        if re.search(r"--name[= ]orion-", joined) or re.search(r"--restart[= ](?!no\b)", joined):
            return [Finding("starts a long-running service container by hand", ctx)]
        return []
    if verb not in CONTAINER_VERBS:
        return []
    names = [w for w in tail if not w.startswith("-") and w not in ctx.created]
    names = [w for w in names if not (_unknown(w) and THROWAWAY.search(w))]
    if ctx.remote or other_host or ctx.other_docker or via_xargs or any(_unknown(w) for w in names):
        hit = names
    else:
        hit = service_containers(names)
    if not hit and not via_xargs:
        return []
    return [Finding(f"runs docker {verb} on {', '.join(hit) or 'a list of containers'}", ctx)]


def _compose(args: list[str], ctx: Ctx) -> list[Finding]:
    flags, rest = _skip_flags(args, COMPOSE_VALUE_FLAGS)
    # A flag's own value is not a dry run: `--profile --dry-run up` starts containers.
    if not rest:
        return []
    after = _not_values(_skip_flags(rest[1:], COMPOSE_RUN_VALUE_FLAGS)[0], COMPOSE_RUN_VALUE_FLAGS) if rest[0] == "run" \
        else _not_values(rest[1:], COMPOSE_VERB_VALUE_FLAGS)
    if "--dry-run" in _not_values(flags, COMPOSE_VALUE_FLAGS) + after or "--help" in after:
        return []
    if rest[0] not in COMPOSE_VERBS and not (rest[0] == "run" and {"-d", "--detach"} & set(rest)):
        return []
    files = [flags[i + 1] for i, f in enumerate(flags[:-1]) if f in {"-f", "--file"}]
    if files and not ctx.remote and all(f.startswith("/tmp/") for f in files):     # a throwaway stack
        return []
    names = [w for w in rest[1:] if not w.startswith("-")]
    target = ", ".join(names or files or [ctx.cwd or "a compose file"])
    here = [_resolve(f, ctx) for f in files or ["docker-compose.yml"]]
    return [Finding(f"runs docker compose {rest[0]} for {target}", ctx, compose=[f for f in here if f])]


def _script(path: str, args: list[str], ctx: Ctx, kind: str) -> list[Finding]:
    """A script run by path. The two deploy scripts are known by name; others are read."""
    name = os.path.basename(path)
    if name == "safe_docker_build.sh":
        flags, rest = _skip_flags(args[1:], COMPOSE_VALUE_FLAGS | {"--compose-file"})
        if not rest or rest[0] not in COMPOSE_VERBS or ctx.preflight:
            return []
        doing = {"up": "deploys (rebuilds or restarts)"}.get(rest[0], f"runs '{rest[0]}' on")
        file = flags[flags.index("--compose-file") + 1] if "--compose-file" in flags[:-1] else "docker-compose.yml"
        return [Finding(f"{doing} {args[0]}", ctx, "up" if rest[0] == "up" else "", _script_top(path, ctx),
                        [f"services/{args[0]}/{file}"])]
    if name == "rebuild_services_from_git_diff.sh":
        if _says(args, {"--dry-run", "--list-only", "-h", "--help"}, REBUILD_PLAIN_FLAGS):
            return []
        named = " ".join(args) if "--services" in args else ""
        return [Finding(f"rebuilds and restarts services (the post-pull deploy run{' ' + named if named else ''})",
                        ctx, "up" if named else "rebuild", _script_top(path, ctx))]
    if name == "install_deploy_permission_gate.py" and "--remove" in args:
        return [Finding("turns off the check that asks you before a deploy", ctx)]
    if name == "apply_orion_readonly_grant.py" and "--ask-juniper" in args:     # not a deploy: a database write
        given = " ".join(a for a in args if a != "--ask-juniper")
        unmerged = ""
        if "--pr" in args[:-1]:     # the version is worked out here; the script refuses when the file it runs is another one
            number = args[args.index("--pr") + 1]
            full = next((p for a in args if a.endswith(".sql") for p in [_resolve(a, ctx)] if p), None)
            blob = _run(["git", "hash-object", full], 5) if full else None
            version = blob.stdout.strip()[:12] if blob is not None and blob.returncode == 0 else "unknown"
            unmerged = f"; NOT MERGED YET: this is version {version} of the file, from pull request #{number}"
        return [Finding(f"changes what Orion may read in the live database, beyond your standing yes ({given}){unmerged}; "
                        "the file may reach a table that holds hidden experiment data", ctx)]
    if {"--check", "--dry-run", "--help"} & set(args):
        return []
    # Over ssh the same path in this host's checkout stands in for the remote file.
    full = _resolve(path, ctx)
    text = _read(full, ctx)
    if text is None:
        parts = set(re.split(r"[-_.]", name))      # it exists only on that host: go by its name and arguments
        if ctx.remote and (COMPOSE_VERBS & set(args) or (parts & MAKE_WORDS and not parts & MAKE_SAFE_WORDS)):
            return [Finding(f"runs {name} {' '.join(args)}", ctx)]
        return []
    if ctx.depth >= MAX_DEPTH:
        return []
    if kind == "program":
        # Repo programs mention docker in comments and messages; only read throwaway ones.
        return _program(text, ctx) if full.startswith(("/tmp/", "/var/tmp/")) else []
    first = text.split("\n", 1)[0]
    if kind == "path" and not (name.endswith(".sh") or re.match(r"#!.*\b(?:ba|z|da|k)?sh\b", first)):
        if re.match(r"#!.*\b(?:python|node)", first) and full.startswith(("/tmp/", "/var/tmp/")):
            return _program(text, ctx)
        return []
    key = (full, tuple(args), ctx.remote, ctx.asked, ctx.cwd)
    if key not in ctx.seen:
        ctx.seen[key] = []         # a script that calls itself is read once
        inner = ctx.child()
        inner.args = args
        inner.vars.update({str(i + 1): a for i, a in enumerate(args)})
        inner.vars["0"] = full or path
        hits = scan(text, inner)
        for f in hits:
            f.what += f" (inside {name})"
        ctx.seen[key] = hits
    return ctx.seen[key]


def _read(full: str | None, ctx: Ctx) -> str | None:
    if not full:
        return None
    if full in ctx.files:          # written earlier in this same command, so not on disk yet
        return ctx.files[full]
    try:
        if not os.path.isfile(full) or os.path.getsize(full) > MAX_SCRIPT_BYTES:
            return None
        with open(full, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _script_top(path: str, ctx: Ctx) -> str | None:
    full = None if ctx.remote else _resolve(path, ctx)
    return deploying_checkout(os.path.dirname(full)) if full and os.path.isfile(full) else None


def _program(text: str, ctx: Ctx) -> list[Finding]:
    """Commands a Python or Node program would run: run-like calls with a string, and word lists."""
    if not PROGRAM_CALLS.search(text):
        return []
    commands = [m.group(2) for m in PROGRAM_STRING.finditer(text)]
    for m in PROGRAM_LIST.finditer(text):
        words = [a or b or (f"${name}_" if name else "''") for a, b, name in PROGRAM_WORD.findall(m.group(1))]
        commands.append(" ".join(w if re.fullmatch(r"[\w./:@=${}-]+", w) else shlex.quote(w) for w in words))
    return [f for c in commands for f in scan(c, ctx.child())]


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
        elif head == "function":                        # function name { body
            words = words[2:]
        elif head in WRAPPERS:
            value_flags, positional = WRAPPERS[head]
            via_xargs = via_xargs or head == "xargs"
            flags, words = _skip_flags(words[1:], value_flags)
            for i, flag in enumerate(flags):
                if head == "env" and flag in {"-C", "--chdir"} and i + 1 < len(flags):
                    ctx = ctx.child()
                    ctx.cwd = _resolve(flags[i + 1], ctx)
            words = words[positional:]
            if len(words) >= 2 and words[0] == "-c":    # flock FILE -c 'command'
                words = ["sh"] + words
        else:
            break
    if not words:
        return []
    head, args = os.path.basename(words[0]), words[1:]
    inputs = stmt.bodies + piped
    if stmt.infile and (head in SHELLS or head == "ssh"):
        text = _read(_resolve(_expand(stmt.infile, ctx), ctx), ctx)
        inputs = inputs + ([text] if text else [])

    if head in {"cat", "echo", "printf", "tee"}:       # remember a script this command writes
        target = stmt.outfile or (next((a for a in args if not a.startswith("-")), "") if head == "tee" else "")
        full = _resolve(_expand(target, ctx), ctx) if target else None
        if full:
            text = "\n".join(inputs if head in {"cat", "tee"} else [" ".join(args)])
            ctx.files[full] = ctx.files.get(full, "") + "\n" + text
        return []
    if head == "trap" and args:
        return scan(args[0], ctx.child())
    if head in {"reboot", "poweroff", "halt", "shutdown"}:
        return [Finding(f"runs {head}, which stops every service", ctx)]
    if head in {"cd", "pushd"}:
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
        inner.asked, inner.ask_text = False, ""     # tmux does not pass the variable on; it must be in the typed command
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
        module = args.index("-m") + 1 if "-m" in args else len(args)
        if args[module:module + 1] and args[module].endswith("apply_orion_readonly_grant"):     # python -m scripts.x
            return _script("apply_orion_readonly_grant.py", args[module + 1:], ctx, "program")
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
        if rest and (rest[0] in SYSTEMCTL_VERBS or (rest[0] in {"enable", "disable"} and "--now" in args)
                     or rest[0] in {"reboot", "poweroff"}):
            return [Finding(f"runs systemctl {' '.join(rest)}", ctx)]
        return []
    if head in {"curl", "wget", "http"}:
        sends = any(a in {"POST", "-XPOST"} or a.startswith(("-d", "--data", "--json", "--post")) for a in args)
        if sends and any(BRINGUP_RE.search(a) for a in args):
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
    elif name in {"DOCKER_HOST", "DOCKER_CONTEXT"}:
        if exported:
            ctx.other_docker = bool(value)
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
    try:
        stmts = parse(text)
    except (Unclosed, RecursionError):
        if FALLBACK.search(text):
            return [Finding("has a quote or bracket that never closes, so this check cannot read it, and it names a deploy command", ctx)]
        return []
    for stmt in stmts:
        if time.monotonic() > ctx.deadline:
            raise OutOfTime
        for sub in stmt.subs:
            found += scan(sub, ctx.child())
        raw = [w for word in stmt.words for w in (ctx.args if word in {"$@", "$*", "${@}", "${*}"} else [word])]
        words = [_expand(w, ctx) for w in raw]
        prefix = 0
        while prefix < len(words) and (words[prefix] in KEYWORDS or re.match(r"[A-Za-z_]\w*=", words[prefix])):
            prefix += 1
        assigns = [w for w in words[:prefix] if "=" in w]
        rest = words[prefix:]
        if rest and " " in rest[0] and raw[prefix].startswith("$") and not rest[0].startswith("$("):   # CMD="docker compose"; $CMD up
            rest = rest[0].split() + rest[1:]
        if rest and rest[0] == "export":
            for w in rest[1:]:
                if "=" in w:
                    _assign(w, ctx, exported=True)
        elif not rest:
            for w in assigns:
                _assign(w, ctx, exported=False)
        else:
            before = ctx.asked, ctx.ask_text, ctx.preflight, ctx.other_docker
            for w in assigns:
                if w.split("=", 1)[0] in {ASK_VAR, "ORION_SAFE_BUILD_PREFLIGHT_ONLY", "DOCKER_HOST", "DOCKER_CONTEXT"}:
                    _assign(w, ctx, exported=True)
            found += _command(rest, stmt, piped, ctx)
            ctx.asked, ctx.ask_text, ctx.preflight, ctx.other_docker = before
        piped = [" ".join(rest[1:])] + stmt.bodies if stmt.op == "|" and rest else []
        if stmt.op == "(":
            saved.append(ctx.cwd)
        elif stmt.op == ")" and saved:
            ctx.cwd = saved.pop()
    return found


# --- what Juniper and Claude are told -------------------------------------------------------------------

def _git_out(top: str, *args: str, timeout: float = 5) -> str | None:
    proc = _run(["git", "-C", top, *args], timeout)
    return proc.stdout.strip() if proc is not None and proc.returncode == 0 else None


def deploy_preview(top: str, kind: str) -> str:
    """Which services this would rebuild, worked out here and not taken from Claude. Picks the same
    starting commit as rebuild_services_from_git_diff.sh: commits whose rebuild never ran are included."""
    unknown = "Could not work out which services this would rebuild."
    state_head, pending = "", []
    try:
        with open(os.path.expanduser("~/.orion/post_pull_deployed_head"), encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i == 0:
                    state_head = line.strip()
                elif line.startswith("pending="):
                    pending = line[len("pending="):].split()
    except OSError:
        pass
    # A pull makes today's HEAD the default base; a direct run uses the previous pull's.
    base = _git_out(top, "rev-parse", "-q", "--verify", ("HEAD" if kind == "pull" else "ORIG_HEAD") + "^{commit}")
    target = "origin/main" if kind == "pull" else "HEAD"
    if base is None:
        return unknown
    if state_head and _git_out(top, "merge-base", "--is-ancestor", state_head, base) is not None:
        base = state_head
    count = _git_out(top, "rev-list", "--count", f"{base}..{target}")
    diff = _git_out(top, "diff", "--name-only", base, target)
    if count is None or diff is None:
        return unknown
    services: list[str] = []
    if diff:
        plan = _run([sys.executable, os.path.join(top, "scripts", "rebuild_affected_services.py"),
                     "--list-only", "--paths", *diff.splitlines()[:3000]], 15, cwd=top)
        if plan is None or plan.returncode:
            return f"{count} commits not deployed yet. {unknown}"
        services = plan.stdout.split()
    services += [s for s in pending if s not in services]
    return (f"{count} commits not deployed yet. Services it would rebuild: "
            f"{', '.join(services) if services else 'none found'}.")


def running_containers(files: list[str]) -> str:
    """The running containers these compose files made: what really stops, not what Claude says stops."""
    proc = _run(["docker", "ps", "--format",
                 '{{.Names}}\t{{.Status}}\t{{.Label "com.docker.compose.project.config_files"}}'], 6)
    if proc is None or proc.returncode != 0:
        return "Could not list the running containers this touches."
    hit = []
    for line in proc.stdout.splitlines():
        name, status, made_by = (line.split("\t") + ["", ""])[:3]
        # An absolute path is compared whole; "services/x/docker-compose.yml" by its end.
        if any(m == f or m.endswith("/" + f) for m in made_by.split(",") for f in files):
            hit.append(f"{name} ({status})")
    return f"Running containers this can stop or replace: {_short_list(hit)}." if hit else "It has no running containers now."


def log_path() -> str:
    return os.environ.get("ORION_DEPLOY_PERMISSION_LOG") or os.path.expanduser("~/.orion/deploy_permission.jsonl")


def record(event: str, payload: dict, **fields) -> None:
    """One line per decision: refused, asked, ran. "ran" after "asked" is Juniper's yes. This log never
    holds a no: "asked" with no "ran" is a no or a prompt nobody answered, and Claude Code tells hooks neither.
    The session's transcript can tell: a no leaves a tool result "The user doesn't want to proceed".
    The command itself is left out, because it can hold a secret; tool_use_id finds it in the transcript.
    Never breaks the decision."""
    try:
        row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, "host": os.uname().nodename,
               "session_id": payload.get("session_id"), "tool_use_id": payload.get("tool_use_id"),
               "permission_mode": payload.get("permission_mode"), "cwd": payload.get("cwd"), **fields}
        os.makedirs(os.path.dirname(log_path()), exist_ok=True)
        fd = os.open(log_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def record_ran(payload: dict, command: str) -> None:
    """After a command ran: if it is one Juniper was asked about, write down that she said yes."""
    try:
        with open(log_path(), encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh.readlines()[-500:]]
    except Exception:
        return
    mine = [r for r in rows if r.get("session_id") == payload.get("session_id")]
    done = {(r.get("asked_at"), r.get("tool_use_id")) for r in mine if r["event"] == "ran"}
    for row in reversed(mine):
        # The call id decides. The stated reason is used only when a side has no id, so a sentence
        # repeated after a no never turns that no into a yes.
        ids = row.get("tool_use_id"), payload.get("tool_use_id")
        by = "tool_use_id" if all(ids) else "claude_says"
        same = ids[0] == ids[1] if all(ids) else any(a and a in command for a in row.get("claude_says", []))
        if row["event"] == "asked" and same and (row["at"], payload.get("tool_use_id")) not in done:
            record("ran", payload, asked_at=row["at"], matched_by=by, what=row.get("what"),
                   failed=payload.get("hook_event_name") == "PostToolUseFailure")
            return


def command_text(payload: dict) -> str:
    """What this tool call runs, as shell text. The context-mode MCP tools run commands without Bash:
    ctx_batch_execute (ctx_batch in newer versions) takes a list, ctx_execute and ctx_execute_file take code in
    a language. Shell and Python are read well; other languages only where they call system() or the like."""
    tool, given = str(payload.get("tool_name") or ""), payload.get("tool_input") or {}
    if tool.endswith(("ctx_batch", "ctx_batch_execute")):
        items = given.get("commands") or []
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except ValueError:
                items = [items]
        texts = [str(i.get("command") or "") if isinstance(i, dict) else str(i) for i in items]
        return "\n".join(f"(\n{t}\n)" for t in texts if t.strip())       # one command's cd does not reach the next
    if tool.endswith(("ctx_execute", "ctx_execute_file")):
        code = str(given.get("code") or "")
        if str(given.get("language") or "shell").lower() in SHELLS | {"shell"}:
            return code
        return f"python3 - <<'ORION_PROGRAM_END'\n{code}\nORION_PROGRAM_END" if code.strip() else ""
    return str(given.get("command") or "")


def decide(command: str, cwd: str, facts: dict | None = None) -> tuple[str, str] | None:
    """facts, when given, receives what the decision log keeps."""
    facts = {} if facts is None else facts
    _give_up_at[0] = time.monotonic() + DECIDE_SECONDS
    found = scan(command, Ctx(cwd))
    if not found:
        return None
    whats = list(dict.fromkeys(f.what for f in found))
    facts.update(what=whats, claude_says=list(dict.fromkeys(f.ask_text for f in found if f.ask_text)))
    missing = [f for f in found if not f.asked or len(f.ask_text) < MIN_ASK_CHARS or len(f.ask_text.split()) < MIN_ASK_WORDS]
    if missing:
        return "deny", (
            f"[deploy-permission] Not run. This command {'; and '.join(whats)}. Only Juniper can approve that.\n"
            "First tell Juniper in plain words: which services, what stops working meanwhile, and for how long. "
            f"Then run it with {ASK_VAR}=\"<that, in one sentence>\" directly in front of the deploying command "
            f"(example: cd /repo && {ASK_VAR}=\"Restarts Hub. Chat is down about a minute.\" git pull). "
            "Juniper then gets a yes/no prompt. The variable approves nothing by itself. "
            "A setting change Juniper approved does not cover the restart it needs. Do not look for another way to run it. "
            "Inside tmux, put it inside the typed command. "
            "If nobody is at the keyboard, leave it undone: say so on the pull request, or on an issue labelled needs-juniper."
        )
    tops = list(dict.fromkeys((f.top, f.kind) for f in found if f.top and f.kind))
    for top in dict.fromkeys(t for t, _ in tops):
        _git_out(top, "fetch", "--quiet", "origin", "main", timeout=10)
    if not any(kind == "pull" for _, kind in tops):      # do not ask for a yes the script would then refuse
        for top, _ in tops:
            if _git_out(top, "rev-list", "--count", "HEAD..origin/main") not in {None, "0"}:
                return "deny", ("[deploy-permission] Not run, and Juniper was not asked: main is behind origin/main, so the "
                                "deploy script would refuse. Ask for a git pull instead; it deploys these commits too.")
    lines = ["DEPLOY: Claude needs your yes."]
    lines += [f"Claude says: {t}" for t in dict.fromkeys(f.ask_text for f in found)]
    lines += [f"This command {w}." for w in whats]
    computed = [deploy_preview(top, kind) for top, kind in tops if kind in {"pull", "rebuild"}]
    files = [c for f in found for c in f.compose or []]
    if files:
        computed.append(running_containers(files))
    facts["computed"] = computed
    lines += computed
    lines.append("Yes runs it once. No changes nothing.")
    return "ask", "\n".join(lines)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
        command = command_text(payload)
        cwd = str(payload.get("cwd") or os.getcwd())
    except Exception:
        return
    if not command.strip():
        return
    if str(payload.get("hook_event_name") or "").startswith("PostToolUse"):
        if ASK_VAR in command:
            record_ran(payload, command)
        return
    facts: dict = {}
    try:
        result = decide(command, cwd, facts)
    except Exception as exc:      # a bug here must not block ordinary work, nor wave a deploy through
        if not FALLBACK.search(command) and not isinstance(exc, OutOfTime):
            return
        result = "ask", f"DEPLOY: the deploy check broke ({type(exc).__name__}) and this command may deploy. Run it?"
    if result is None:
        return
    decision, reason = result
    if decision == "ask" and payload.get("permission_mode") == "bypassPermissions":
        # Claude Code's documentation lists what still prompts in this mode. A hook's "ask" is not on the list.
        decision, reason = "deny", ("[deploy-permission] Not run. This session skips permission prompts (bypassPermissions), so "
                                    "Juniper may never see the question. Ask Juniper to switch the mode with Shift+Tab, then run it again.")
    record("asked" if decision == "ask" else "refused", payload, **facts)
    sys.stdout.write(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": decision, "permissionDecisionReason": reason,
    }}, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--record-refusal"]:      # called by the deploy scripts when they refuse
        record("refused", {"session_id": os.environ.get("CLAUDE_CODE_SESSION_ID"), "cwd": os.getcwd()},
               what=[" ".join(sys.argv[2:])], claude_says=[], by="deploy script")
    else:
        main()
