#!/usr/bin/env python3
"""Stop hook: every GitHub number in a reply says whether it is a PR or an issue.

Juniper can't tell PR numbers from issue numbers when a reply writes a bare
"#4193". This hook reads the reply that just ended (the Stop payload's
last_assistant_message) and finds each "#N" that has no kind word before it
("PR", "PRs", "pull request", "issue", "issues"). A kind word also covers a
list that follows it: "PRs #4194, #4196 and #4192". The hook also catches a
wrong kind word ("PR #4193" when 4193 is an issue). It looks numbers up on
GitHub only when the cache does not know them, because a number's kind never
changes.

When it finds a problem it blocks the stop once, with a reason that names the
right kind of each number, so the agent sends one short line that labels them.
It never blocks twice in a row (stop_hook_active), and any error means no
output and exit 0.

It checks only what a person reads live, so it does nothing in headless runs
(claude -p and the Agent SDK set CLAUDE_CODE_ENTRYPOINT to "sdk-..."). Those
turns' output can be machine-parsed (Orion's round-up answers), and a forced
extra line would break the parse. A number whose kind cannot be looked up
(gh down, refused, or past the lookup cap) is skipped, not flagged: the hook
asks only for fixes it can name.

Not checked: code (fenced blocks and inline backticks), numbers under 1000
("#333" is a colour, "#1" a rank), and other repos' refs ("owner/repo#12").

Env:
  CLAUDE_PROJECT_DIR    the repo whose numbers these are (Claude Code sets it)
  ORION_GH_REF_CACHE    cache file (default ~/.cache/orion/github_ref_kinds.json)
  ORION_GH_REF_OFFLINE  "1" = never call gh or git; use the cache only (tests)
  ORION_GH_REF_REPO     owner/repo, overrides the git remote (tests)
  CLAUDE_CODE_ENTRYPOINT  set by Claude Code: "cli" interactive, "sdk-cli" for claude -p
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_LOOKUPS = 12
GH_TIMEOUT_S = 4  # two lookup rounds at most, each one parallel round: 8 s < the 20 s hook limit

ZW = "\N{ZERO WIDTH SPACE}?"
# "#4193", also "#" + zero-width space + "4193" (some replies use that to stop
# GitHub linking). Not "C#", "repo#4193", "&#1234;" or "#4193abc".
REF_RE = re.compile(r"(?<![\w&#])#" + ZW + r"(\d{4,5})(?!\w)")
FENCE_RE = re.compile(r"^[ \t]*(\x60{3,}|~{3,}).*?(?:^[ \t]*\1[ \t]*$|\Z)", re.S | re.M)
INLINE_CODE_RE = re.compile(r"(\x60+)[^\x60\n]+?\1")
# Markdown that may sit between a kind word and its number: **PR #4192**, [PR #4192](...), PR (#4192).
LEAD_RE = re.compile(r"[ \t*_\[(]*$")
KIND_RE = re.compile(r"(?:\b(?P<pr>PRs?|pull[ \t-]+requests?)|\b(?P<issue>issues?))$", re.I)
# A list link back to the ref before it: "#4194, #4196", "#4194 and #4196", "#4192/#4193".
LIST_LINK_RE = re.compile(
    r"#" + ZW + r"\d+[*_\])]*[ \t]*(?:,[ \t]*(?:and\b|or\b)?|;|&|/|\band\b|\bor\b)[ \t*_\[(]*$", re.I
)


def cache_path() -> Path:
    raw = os.environ.get("ORION_GH_REF_CACHE")
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "orion" / "github_ref_kinds.json"


def strip_code(text: str) -> str:
    blank = lambda m: " " * len(m.group(0))  # noqa: E731 - keep offsets
    return INLINE_CODE_RE.sub(blank, FENCE_RE.sub(blank, text))


def label_before(text: str, start: int) -> str | None:
    """'pr', 'issue', or None: the kind word right before the ref, or before the
    first ref of the list it belongs to. Never crosses a line break."""
    p = text[max(0, start - 400):start]
    p = p[p.rfind("\n") + 1:]
    for _ in range(50):
        m = KIND_RE.search(LEAD_RE.sub("", p))
        if m:
            return "pr" if m.group("pr") else "issue"
        link = LIST_LINK_RE.search(p)
        if not link:
            return None
        p = p[:link.start()]
    return None


def find_refs(text: str) -> list[tuple[str, str | None]]:
    """(number, label) per ref, in order of first appearance, one per pair."""
    clean = strip_code(text)
    seen: set[tuple[str, str | None]] = set()
    out: list[tuple[str, str | None]] = []
    for m in REF_RE.finditer(clean):
        key = (m.group(1), label_before(clean, m.start()))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def repo_slug() -> str | None:
    override = os.environ.get("ORION_GH_REF_REPO")
    if override:
        return override
    if os.environ.get("ORION_GH_REF_OFFLINE") == "1":
        return None
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    if not project:
        return None
    try:
        url = subprocess.run(["git", "-C", project, "remote", "get-url", "origin"],
                             capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return None
    m = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?$", url)
    return m.group(1) if m else None


def load_cache() -> dict[str, str]:
    try:
        data = json.loads(cache_path().read_text(encoding="utf-8"))
        return {str(k): v for k, v in data.items() if v in ("pr", "issue")}
    except Exception:
        return {}


def save_cache(cache: dict[str, str]) -> None:
    try:
        p = cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
        tmp.replace(p)
    except Exception:
        pass


def gh_lookup(repo: str, n: str) -> tuple[str, str] | None:
    """(kind, state) from GitHub; state is open, closed or merged."""
    try:
        proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/issues/{n}", "--jq",
             '[(if .pull_request then "pr" else "issue" end), .state, (.pull_request.merged_at // "")] | @tsv'],
            capture_output=True, text=True, timeout=GH_TIMEOUT_S,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    parts = proc.stdout.rstrip("\n").split("\t")
    if len(parts) < 2 or parts[0] not in ("pr", "issue"):
        return None
    state = "merged" if parts[0] == "pr" and len(parts) > 2 and parts[2] else parts[1]
    return parts[0], state


def lookup_many(repo: str | None, numbers: list[str]) -> dict[str, tuple[str, str]]:
    if not repo or not numbers or os.environ.get("ORION_GH_REF_OFFLINE") == "1":
        return {}
    numbers = numbers[:MAX_LOOKUPS]
    with ThreadPoolExecutor(max_workers=MAX_LOOKUPS) as pool:
        results = pool.map(lambda n: gh_lookup(repo, n), numbers)
    return {n: r for n, r in zip(numbers, results) if r}


def headless() -> bool:
    return os.environ.get("CLAUDE_CODE_ENTRYPOINT", "").startswith("sdk")


def describe(n: str, kind: str, state: str | None) -> str:
    word = "PR" if kind == "pr" else "issue"
    return f"{word} #{n}" + (f" ({state})" if state else "")


def problems(text: str) -> list[str]:
    refs = find_refs(text)
    if not refs:
        return []
    repo = repo_slug()
    key = (lambda n: f"{repo}#{n}") if repo else (lambda n: n)
    cache = load_cache()
    numbers = list(dict.fromkeys(n for n, _ in refs))
    found = lookup_many(repo, [n for n in numbers if key(n) not in cache])
    for n, (kind, _state) in found.items():
        cache[key(n)] = kind
    if found:
        save_cache(cache)

    flagged: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for n, label in refs:
        kind = cache.get(key(n))
        if kind is None:  # unknown: cannot name the fix, so do not ask for one
            continue
        if n not in seen and (label is None or label != kind):
            seen.add(n)
            flagged.append((n, label))
    if not flagged:
        return []
    found.update(lookup_many(repo, [n for n, _ in flagged if n not in found]))  # state for the message
    out: list[str] = []
    for n, label in flagged:
        kind = cache[key(n)]
        state = found[n][1] if n in found else None
        if label is None:
            out.append(f"bare #{n} -> write {describe(n, kind, state)}")
        else:
            wrong = "PR" if label == "pr" else "issue"
            out.append(f"{wrong} #{n} is wrong -> it is {describe(n, kind, state)}")
    return out


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return 0
    if headless() or not isinstance(payload, dict) or payload.get("stop_hook_active"):
        return 0
    text = payload.get("last_assistant_message")
    if not isinstance(text, str) or "#" not in text:
        return 0
    try:
        found = problems(text)
    except Exception:
        return 0
    if not found:
        return 0
    reason = (
        "Juniper can't tell PR numbers from issue numbers. Your last reply has GitHub "
        "numbers without the right kind word:\n- " + "\n- ".join(found) + "\n"
        "Do not repeat the reply. Send one short line that names each one, for example "
        "\"To be clear: PR #4194 (merged), issue #4193 (open).\" "
        "From now on write \"PR #N\" or \"issue #N\" every time."
    )
    print(json.dumps({"decision": "block", "reason": reason}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
