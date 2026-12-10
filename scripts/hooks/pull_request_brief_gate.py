#!/usr/bin/env python3
"""The plain-language brief on a pull request.

Two modes, switched only by ``--event`` (design 2026-12-07, Orion round 3):

- Hook mode (no flag). Reads the hook payload on stdin. Refuses ``gh pr create``
  and ``create_pull_request`` when the six-part brief is missing or empty.
  Makes no network call. A crash logs and lets the command through.
- CI mode (``--event <path>``). Reads ``pull_request.body`` from that file, the
  description GitHub stored, and checks each ``issue #N`` in Related tickets
  against the GitHub issues API. The label ``no-brief`` waives this path and
  prints ``waived by label``. The client hook does not read that label.
  Every outcome (checked, waived, failed) is appended to the step summary and
  printed as an annotation. The checks list shows both greens as pass; only the annotation
  (and the label) tell a waived green from a checked green.

The brief is for Juniper. This script does not send it to Orion.

Hook overrides, not service env: ``ORION_ALLOW_PR_NO_BRIEF=1`` waives the client
hook for one command. ``ORION_PULL_REQUEST_BRIEF_GATE=0`` turns the client hook
off. Neither key is read in CI mode. A waiver is written to
``~/.orion/env-backups/overrides.log`` and, when the branch already has a
thread, posted the way the draft gate posts an env-check waiver.
See docs/agent-contract/pull-request-brief.md.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_HOOKS = Path(__file__).resolve().parent
if str(_HOOKS) not in sys.path:
    sys.path.insert(0, str(_HOOKS))

import pr_draft_gate as draft  # noqa: E402

DOC = "docs/agent-contract/pull-request-brief.md"
HEADINGS = (
    "## Why this exists",
    "## The broader arc",
    "## What came before",
    "## Related tickets",
    "## What this changes",
    "## What this does not do",
)
SUMMARY = "## Summary"
_PLACEHOLDERS = {"tbd", "todo", "na", "n/a", "none", "placeholder", "wip", "fixme"}
_URL_RE = re.compile(r"https?://\S+")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_ISSUE_TOKEN_RE = re.compile(r"#\d+")
_ISSUE_REF_RE = re.compile(r"issue #(\d+)", re.IGNORECASE)
# GitHub closing keywords stay legal (CLAUDE.md: "Fixes #4193" stays as it is) and are looked up too.
_CLOSING_REF_RE = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?) #(\d+)", re.IGNORECASE)
_LABELED_REF_RE = re.compile(
    r"\b(?:issues?|prs?|pull requests?|close[sd]?|fix(?:e[sd])?|resolve[sd]?) #\d+", re.IGNORECASE)
_BARE_REF_RE = re.compile(r"(?<![\w&/])#(\d+)\b")
_ISSUE_URL_RE = re.compile(r"github\.com/[^/\s]+/[^/\s]+/issues/(\d+)")
_CODE_SPAN_RE = re.compile(r"`[^`\n]*`")
WAIVER_LABEL = "no-brief"  # a GitHub repo setting, not a file: see the procedure doc
_KILL = "ORION_PULL_REQUEST_BRIEF_GATE"
_ALLOW = "ORION_ALLOW_PR_NO_BRIEF"


def _enabled() -> bool:
    return os.environ.get(_KILL, "1").strip().lower() not in ("0", "false", "off", "no")


def _log(line: str) -> None:
    """One line, path read at call time so a test can point the log at a temp home."""
    try:
        path = Path(os.environ.get("ORION_SESSION_THREADS_LOG", "~/.orion/session_threads_hooks.log")).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"{stamp} pull_request_brief_gate {line}\n")
    except Exception:  # noqa: BLE001 -- a log failure must not become a refusal
        pass


def _deny(reason: str) -> None:
    sys.stdout.write(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}}))


def _see(reason: str) -> str:
    if DOC in reason:
        return reason
    return f"{reason} See {DOC}."


def _words(text: str) -> list[str]:
    text = _LINK_RE.sub(r"\1", text or "")
    text = _URL_RE.sub(" ", text)
    text = _ISSUE_TOKEN_RE.sub(" ", text)
    out = []
    for tok in text.split():
        core = tok.strip(".,;:!?\"'`()[]{}*")
        if core:
            out.append(core)
    return out


def _visible(text: str) -> list[tuple[str, bool]]:
    """(line, hidden). Hidden lines are inside a ``` or ~~~ fence, including the fence line."""
    rows: list[tuple[str, bool]] = []
    fence: Optional[str] = None
    for line in (text or "").splitlines():
        stripped = line.strip()
        if fence:
            rows.append((line, True))
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            rows.append((line, True))
            continue
        rows.append((line, False))
    return rows


def _sections(text: str) -> list[tuple[str, str]]:
    """Level-2 headings outside fences, in order, each with the text up to the next such heading."""
    rows = _visible(text)
    heads = [i for i, (line, hidden) in enumerate(rows) if not hidden and line.strip().startswith("## ")]
    out = []
    for n, i in enumerate(heads):
        title = rows[i][0].strip()
        end = heads[n + 1] if n + 1 < len(heads) else len(rows)
        body = "\n".join(rows[j][0] for j in range(i + 1, end))
        out.append((title, body))
    return out


def bare_refs(body: str) -> list[str]:
    """``#N`` in visible text with no kind word before it (issue, PR, pull request, or a closing keyword)."""
    visible = "\n".join(line for line, hidden in _visible(body) if not hidden)
    visible = _CODE_SPAN_RE.sub(" ", visible)
    visible = _URL_RE.sub(" ", visible)
    visible = _LABELED_REF_RE.sub(" ", visible)
    return _BARE_REF_RE.findall(visible)


def check_text(text: str) -> Optional[str]:
    """A refusal naming the part, or None when the brief is present and not empty."""
    found = _sections(text)
    titles = [title for title, _ in found]
    missing = [h for h in HEADINGS if h not in titles]
    if missing:
        names = ", ".join(h[3:] for h in missing)
        return _see(f"Missing: {names}.")
    positions = [titles.index(h) for h in HEADINGS]
    if positions != sorted(positions):
        return _see("The six parts are out of order.")
    if SUMMARY not in titles:
        return _see("The technical report is missing. It starts at ## Summary, after the brief.")
    if titles.index(SUMMARY) < titles.index(HEADINGS[-1]):
        return _see("The brief has to come before ## Summary.")
    bodies = dict(found)
    for heading in HEADINGS:
        body = bodies.get(heading, "")
        words = _words(body)
        name = heading[3:]
        if heading == "## The broader arc" and "No broader arc found" in body:
            rest = _words(body.replace("No broader arc found", "", 1))
            if len(rest) < 4:
                return _see(f"{name} says no broader arc was found but does not say what was searched.")
        if len(words) < 6 or (words and all(w.lower() in _PLACEHOLDERS for w in words)):
            return _see(f"{name} is empty.")
    bare = bare_refs(bodies.get("## Related tickets", ""))
    if bare:
        return _see(f"Related tickets has a bare #{bare[0]}. Write issue #{bare[0]} or PR #{bare[0]}.")
    return None


def issue_numbers(text: str) -> list[str]:
    """Issue numbers in Related tickets, first-seen order: ``issue #N``, closing keywords, issue links."""
    for title, body in _sections(text):
        if title == "## Related tickets":
            found = [(m.start(), m.group(1)) for rx in (_ISSUE_REF_RE, _CLOSING_REF_RE, _ISSUE_URL_RE)
                     for m in rx.finditer(body)]
            out: list[str] = []
            for _pos, number in sorted(found, key=lambda row: row[0]):
                if number not in out:
                    out.append(number)
            return out
    return []


def capture_heredocs(command: str) -> list[tuple[str, str, str]]:
    """(delimiter, body, start line), using the same queue rule as ``strip_heredocs``."""
    records: list[tuple[str, str, str]] = []
    pending: list[list[Any]] = []
    for line in (command or "").split("\n"):
        if pending:
            if line.strip() == pending[0][0]:
                delim, lines, start = pending.pop(0)
                records.append((delim, "\n".join(lines), start))
            else:
                pending[0][1].append(line)
            continue
        for match in draft._HEREDOC_RE.finditer(line):
            pending.append([match.group(2), [], line])
    return records


def _flag(args: list[str], *names: str) -> Optional[str]:
    for i, arg in enumerate(args):
        if arg in names and i + 1 < len(args):
            return args[i + 1]
        for name in names:
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def _has_fill(args: list[str]) -> bool:
    return any(a == "--fill" or a.startswith("--fill=") or a.startswith("--fill-") for a in args)


def _unreadable() -> str:
    return _see(
        "The pull request description cannot be read from this command. "
        "Put the brief in --body \"$(cat <<'EOF' ... EOF)\", or write the file in an earlier command "
        "and then run gh pr create.")


def _body_from_args(command: str, args: list[str]) -> tuple[Optional[str], Optional[str]]:
    """(text, refusal). Refusal set means stop. Text None and refusal None means no body flag."""
    records = capture_heredocs(command)
    inline = _flag(args, "--body", "-b")
    if inline is not None:
        if draft._HEREDOC_RE.search(inline):
            delim = draft._HEREDOC_RE.search(inline).group(2)
            for got, body, start in records:
                if got == delim and ("--body" in start or "-b" in start or "<<'" in start or "<<" in start):
                    return body, None
            if records:
                return records[0][1], None
            return None, _unreadable()
        if inline.startswith("$"):
            return None, _unreadable()
        return inline, None
    path = _flag(args, "--body-file", "-F")
    if path is not None:
        name = Path(path).name
        for _delim, body, start in records:
            if name and name in start:
                return body, None
        return None, None  # caller reads the file
    if _has_fill(args):
        return None, _unreadable()
    return None, _unreadable()


def _base_dir(payload: dict, cd: str) -> str:
    if cd and Path(cd).is_absolute():
        return cd
    session_id = str(payload.get("session_id") or "")
    worktree = ""
    try:
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import orion_session_thread_lib as lib
        worktree = str(lib.identity(session_id).get("worktree") or "")
    except Exception:  # noqa: BLE001 -- no board: fall through to the payload cwd
        worktree = ""
    return worktree or str(payload.get("cwd") or "")


def _read_file(path: str, base: str) -> Optional[str]:
    candidate = Path(path)
    if not candidate.is_absolute():
        if not base:
            return None
        candidate = Path(base) / candidate
    try:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    except OSError:
        return None
    return None


def _record_waiver(kind: str, label: str, *, where: str, session_id: str) -> None:
    _log(kind)
    try:
        folder = Path.home() / ".orion" / "env-backups"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        key = f"{_ALLOW}=1" if kind == "override" else f"{_KILL}=0"
        line = f"{stamp}\t{key}\t{label}\t?\n"
        fd = os.open(folder / "overrides.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)
    except OSError:
        pass
    try:
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import orion_session_thread_lib as lib
        key = _ALLOW if kind == "override" else _KILL
        draft.report_override(
            lib, label, where=where, repo="", session_id=session_id,
            text=(f"{label} used {key}. The client hook did not require the brief. "
                  "The GitHub check still reads the stored description."))
    except Exception as exc:  # noqa: BLE001 -- a waiver still stands if Hub is down
        _log(f"override_report_failed err={type(exc).__name__}")


def _command_of(payload: dict) -> str:
    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict) and tool_input.get("command"):
        return str(tool_input.get("command") or "")
    return str(payload.get("command") or "")


def evaluate(payload: dict) -> Optional[str]:
    """Refusal text, or None to allow. Hook mode: no issue lookup, no socket."""
    if not isinstance(payload, dict):
        return None
    tool = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    if tool.endswith("__create_pull_request"):
        if not _enabled() or os.environ.get(_ALLOW) == "1":
            if not _enabled():
                _record_waiver("disabled", "create_pull_request", where=str(payload.get("cwd") or ""),
                               session_id=str(payload.get("session_id") or ""))
            else:
                _record_waiver("override", "create_pull_request", where=str(payload.get("cwd") or ""),
                               session_id=str(payload.get("session_id") or ""))
            return None
        body = tool_input.get("body")
        if not isinstance(body, str):
            return _unreadable()
        return check_text(body)
    if tool.startswith("mcp__"):
        return None
    command = _command_of(payload)
    if "gh" not in command or "pr" not in command:
        return None
    try:
        commands = draft.gh_pr_commands(command)
    except ValueError:
        return None
    creates = [c for c in commands if c["verb"] == "create" and not draft._is_help(c["args"])]
    if not creates:
        return None
    if not _enabled():
        _record_waiver("disabled", "gh pr create", where=str(payload.get("cwd") or ""),
                       session_id=str(payload.get("session_id") or ""))
        return None
    for created in creates:
        if created["env"].get(_ALLOW) == "1" or os.environ.get(_ALLOW) == "1":
            _record_waiver("override", "gh pr create", where=_base_dir(payload, created.get("cd") or ""),
                           session_id=str(payload.get("session_id") or ""))
            continue
        text, refusal = _body_from_args(command, created["args"])
        if refusal:
            return refusal
        if text is None:
            path = _flag(created["args"], "--body-file", "-F") or ""
            text = _read_file(path, _base_dir(payload, created.get("cd") or ""))
            if text is None:
                return _unreadable()
        reason = check_text(text)
        if reason:
            return reason
    return None


def lookup_issue(full_name: str, number: str, *, timeout: float = 10.0) -> str:
    """``issue``, ``pull``, ``missing``, or ``error``. CI mode only."""
    import urllib.error
    import urllib.request

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    url = f"https://api.github.com/repos/{full_name}/issues/{int(number)}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "orion-pull-request-brief"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "missing"
        return "error"
    except Exception:  # noqa: BLE001 -- timeout, network, bad JSON: fail closed
        return "error"
    if isinstance(payload, dict) and payload.get("pull_request"):
        return "pull"
    return "issue"


def label_waiver(event: dict) -> Optional[str]:
    """The no-brief label waives the GitHub check. The client hook never reads it."""
    pull = event.get("pull_request") if isinstance(event, dict) else None
    labels = pull.get("labels") if isinstance(pull, dict) else None
    if not isinstance(labels, list):
        return None
    for item in labels:
        name = item.get("name") if isinstance(item, dict) else item
        # GitHub treats label names as the same label whatever the case.
        if isinstance(name, str) and name.strip().lower() == WAIVER_LABEL:
            return (f"waived by label {WAIVER_LABEL}. "
                    "The six parts and the issue lookup were not checked.")
    return None


def checked_line(event: dict) -> str:
    """What a passing run verified, in one line. Call only after check_event returned None."""
    pull = event.get("pull_request") if isinstance(event.get("pull_request"), dict) else {}
    numbers = issue_numbers(str(pull.get("body") or ""))
    if not numbers:
        return "checked: the six parts are present. Related tickets names no issue number, so nothing was looked up."
    listed = ", ".join(f"issue #{n}" for n in numbers)
    return f"checked: the six parts are present. Looked up in this repo and found as issues: {listed}."


def _report(level: str, line: str) -> None:
    """One outcome line: an annotation on the check run, and appended to the step summary.

    Reporting never changes the verdict: a failure here is swallowed, and the caller's exit code stands.
    """
    try:
        escaped = line.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::{level} title=pull-request-brief::{escaped}")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as fh:  # append: other steps may write here too
                fh.write(f"pull-request-brief: {line}\n")
    except Exception:  # noqa: BLE001 -- e.g. an encoding error on stdout, or an unwritable summary file
        pass


def check_event(event: dict) -> Optional[str]:
    """Refusal for a GitHub pull_request event, or None. This is the CI path."""
    pull = event.get("pull_request") if isinstance(event, dict) else None
    body = pull.get("body") if isinstance(pull, dict) else None
    if not isinstance(body, str):
        return _see("The stored description is missing.")
    reason = check_text(body)
    if reason:
        return reason
    numbers = issue_numbers(body)
    if not numbers:
        return None
    repo = event.get("repository") if isinstance(event.get("repository"), dict) else {}
    full_name = str(repo.get("full_name") or "")
    if not full_name:
        return _see(f"Could not check issue #{numbers[0]}.")
    for number in numbers:
        kind = lookup_issue(full_name, number)
        if kind == "missing":
            return _see(f"issue #{number} is not an issue in this repo.")
        if kind == "pull":
            return _see(f"issue #{number} is a pull request, not an issue.")
        if kind != "issue":
            return _see(f"Could not check issue #{number}.")
    return None


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--event":
        path = argv[1] if len(argv) > 1 else ""
        try:
            event = json.loads(Path(path).read_text(encoding="utf-8"))
            event = event if isinstance(event, dict) else {}
            waived = label_waiver(event)
            if waived:
                print(waived)
                _report("notice", waived)
                return 0
            reason = check_event(event)
        except Exception as exc:  # noqa: BLE001 -- CI fail closed when the event cannot be read
            print(f"Could not read the pull request event ({type(exc).__name__}).", file=sys.stderr)
            _report("error", f"failed: could not read the pull request event ({type(exc).__name__}).")
            return 1
        if reason:
            print(reason, file=sys.stderr)
            _report("error", f"failed: {reason}")
            return 1
        line = checked_line(event)
        print(line)
        _report("notice", line)
        return 0
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        if not isinstance(payload, dict):
            return 0
        reason = evaluate(payload)
    except Exception as exc:  # noqa: BLE001 -- a bug in the hook never blocks the command
        _log(f"failed err={type(exc).__name__}: {str(exc)[:200]}")
        return 0
    if reason:
        _log(f"deny why={reason[:160]!r}")
        _deny(reason)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        _log(f"failed err={type(exc).__name__}: {str(exc)[:200]}")
        # The client hook never blocks on its own bug. The GitHub check fails closed.
        raise SystemExit(1 if "--event" in sys.argv[1:] else 0)
