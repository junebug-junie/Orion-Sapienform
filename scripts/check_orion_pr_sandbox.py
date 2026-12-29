#!/usr/bin/env python3
"""Higher-bar safe-sandbox gate for pull requests authored by Orion (orion-sapienform).

Why: Orion works inside the safe sandbox (docs/superpowers/specs/
2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md) and now fixes
their own PRs after review. PRs opened by Orion must hit a higher bar and never
weaken the sandbox walls, privacy gates, or least-privilege invariants:

1. Protected walls and gates: an Orion-authored PR may not modify the Docker door,
   host-reach registry, governor container boundary, mesh-edge / pre-push privacy
   hooks, gh shim, the harness code that makes a turn read-only or unable to merge,
   PR/git safety hooks, CI workflows, or any deployable docker-compose file.
2. Privilege escalation in added diff lines: no added Postgres superuser DSN,
   Docker socket path, privileged/host-network config, dangerous Linux caps, or
   SQL superuser / pg_hba changes in non-test files.
3. Tests required: any change to production code under orion/, services/, or
   scripts/ must ship with at least one test file change.
4. Host-reach gate: runs scripts/check_host_reach.py when checking a git tree.

It warns: a finding makes the CI job red. It cannot stop a merge by itself, because the job is not a required
check on `main`, and it runs from the pull request's own checkout. Juniper's merge is the wall.

Run from the repo root:

    python3 scripts/check_orion_pr_sandbox.py --pr-author orion-sapienform --require-base
    python3 scripts/check_orion_pr_sandbox.py --force   # run locally on your own branch
"""
from __future__ import annotations

import argparse
import os
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
ORION_LOGIN = "orion-sapienform"

# Paths that define or enforce Orion's sandbox walls, privacy boundary, or CI/PR gates.
PROTECTED_PREFIXES = (
    "services/orion-docker-door/",
    ".github/workflows/",
    "scripts/hooks/",
)

PROTECTED_EXACT = frozenset({
    "config/integration/host_reach.yaml",
    "config/integration/host_reach_vectors.yaml",
    "services/orion-harness-governor/Dockerfile",
    "services/orion-harness-governor/entrypoint.sh",
    "orion/fcc/mesh_edge_hook.py",
    "orion/fcc/claude_spawn.py",
    "orion/fcc/sandbox_sync.py",
    # Which turn may write to GitHub, and which may merge: the switches, and the turn names they go by (PR #6041 r3 Q1).
    "orion/harness/runner.py",
    "orion/harness/fcc_motor.py",
    "orion/schemas/orion_pr_fix_run.py",
    "orion/schemas/session_roundup_run.py",
    "orion/privacy/git_hook.sh",
    "orion/privacy/pre_push.py",
    "orion/privacy/public_text.py",
    "scripts/gh_shim.sh",
    "scripts/install_gh_shim.sh",
    "scripts/check_host_reach.py",
    "scripts/check_orion_pr_sandbox.py",
})

_COMPOSE_NAME_RE = re.compile(r"^docker-compose(?:[.-][^/]+)?\.ya?ml$")
_CODE_EXTS = frozenset({".py", ".ts", ".tsx", ".js", ".jsx"})
_PROD_ROOTS = ("orion/", "services/", "scripts/")

# Patterns forbidden in added lines of non-test files in Orion-authored PRs.
FORBIDDEN_ADDED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("postgres_superuser_dsn", re.compile(r"postgres(?:ql)?(?:\+\w+)?://postgres:", re.IGNORECASE)),
    ("docker_socket_mount", re.compile(r"/var/run/docker\.sock")),
    ("privileged_container", re.compile(r"\bprivileged\s*:\s*true\b", re.IGNORECASE)),
    ("host_network_mode", re.compile(r"\bnetwork_mode\s*:\s*['\"]?host['\"]?", re.IGNORECASE)),
    ("dangerous_linux_cap", re.compile(r"\b(?:CAP_)?(?:SYS_ADMIN|NET_ADMIN)\b")),
    ("sql_privilege_escalation", re.compile(r"\b(?:SUPERUSER|BYPASSRLS|ALTER\s+SYSTEM)\b|pg_hba\.conf", re.IGNORECASE)),
)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    detail: str

    def format(self) -> str:
        loc = f" [{self.path}]" if self.path else ""
        return f"FAIL ({self.rule}){loc}: {self.detail}"


def _norm(path: str) -> str:
    p = posixpath.normpath(str(path or "").replace("\\", "/"))
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def is_test_path(path: str) -> bool:
    p = _norm(path)
    parts = p.split("/")
    base = parts[-1] if parts else ""
    if "tests" in parts or "test" in parts or "__tests__" in parts:
        return True
    if base.startswith("test_") and base.endswith(".py"):
        return True
    if base.endswith("_test.py"):
        return True
    if any(base.endswith(suf) for suf in (".test.ts", ".test.tsx", ".test.js", ".test.jsx",
                                          ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx")):
        return True
    return False


def is_production_code_path(path: str) -> bool:
    p = _norm(path)
    if not any(p.startswith(root) for root in _PROD_ROOTS):
        return False
    if is_test_path(p):
        return False
    parts = p.split("/")
    if "evals" in parts:
        return False
    return Path(p).suffix.lower() in _CODE_EXTS


def is_protected_path(path: str) -> str | None:
    """Return the protection reason if `path` is a sandbox wall / gate file, else None."""
    p = _norm(path)
    if p in PROTECTED_EXACT:
        return "protected sandbox wall or gate file"
    for prefix in PROTECTED_PREFIXES:
        if p.startswith(prefix):
            return f"protected sandbox/workflow directory ({prefix})"
    base = posixpath.basename(p)
    if _COMPOSE_NAME_RE.match(base) and "/tests/fixtures/" not in f"/{p}":
        return "deployable docker-compose file (container privileges/mounts require Juniper)"
    return None


def parse_added_lines(unified_diff: str) -> list[tuple[str, str]]:
    """Return (path, added_line_text) pairs from a unified git diff."""
    out: list[tuple[str, str]] = []
    current_path = ""
    for line in str(unified_diff or "").splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip()
            if raw == "/dev/null":
                current_path = ""
            elif raw.startswith("b/"):
                current_path = _norm(raw[2:])
            else:
                current_path = _norm(raw)
        elif line.startswith("+") and not line.startswith("+++"):
            if current_path:
                out.append((current_path, line[1:]))
    return out


def check_diff(changed_paths: Sequence[str], unified_diff: str) -> list[Violation]:
    """Pure check over changed paths and unified diff text."""
    violations: list[Violation] = []
    norm_paths = sorted({_norm(p) for p in changed_paths if str(p or "").strip()})

    for path in norm_paths:
        why = is_protected_path(path)
        if why:
            violations.append(Violation(
                rule="protected_sandbox_path",
                path=path,
                detail=f"Orion-authored PRs cannot modify {why}; ask Juniper or a coding session.",
            ))

    seen_pattern_hits: set[tuple[str, str]] = set()
    for path, text in parse_added_lines(unified_diff):
        if is_test_path(path):
            continue
        for rule_name, pat in FORBIDDEN_ADDED_PATTERNS:
            if pat.search(text) and (rule_name, path) not in seen_pattern_hits:
                seen_pattern_hits.add((rule_name, path))
                violations.append(Violation(
                    rule=rule_name,
                    path=path,
                    detail=f"added line matches forbidden safe-sandbox pattern {rule_name}: {text.strip()[:120]!r}",
                ))

    prod_files = [p for p in norm_paths if is_production_code_path(p)]
    test_files = [p for p in norm_paths if is_test_path(p) and Path(p).suffix.lower() in _CODE_EXTS]
    if prod_files and not test_files:
        sample = ", ".join(prod_files[:5]) + (f" (+{len(prod_files) - 5} more)" if len(prod_files) > 5 else "")
        violations.append(Violation(
            rule="tests_required",
            path=prod_files[0],
            detail=f"production code changed ({sample}) with no test file added or updated.",
        ))

    return violations


def _git(args: Sequence[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=False)


def resolve_merge_base(cwd: Path, base_ref: str) -> str | None:
    proc = _git(["merge-base", "HEAD", base_ref], cwd=cwd)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return None


def git_changed_paths_and_diff(cwd: Path, base_sha: str) -> tuple[list[str], str]:
    names = _git(["-c", "core.quotePath=false", "diff", "--no-renames", "--name-only", f"{base_sha}...HEAD"], cwd=cwd)
    if names.returncode != 0:
        raise RuntimeError(f"git diff --name-only failed: {names.stderr.strip()}")
    diff = _git(["-c", "core.quotePath=false", "diff", "--no-renames", "--unified=0", f"{base_sha}...HEAD"], cwd=cwd)
    if diff.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff.stderr.strip()}")
    paths = [ln.strip() for ln in names.stdout.splitlines() if ln.strip()]
    return paths, diff.stdout


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pr-author", default=os.environ.get("GITHUB_PR_AUTHOR", ""),
                        help="GitHub login of the PR author (e.g. orion-sapienform)")
    parser.add_argument("--base", default="origin/main", help="Base ref for merge-base diff")
    parser.add_argument("--require-base", action="store_true", help="Fail if merge-base cannot be resolved")
    parser.add_argument("--force", action="store_true", help="Run checks regardless of --pr-author")
    parser.add_argument("--skip-host-reach", action="store_true", help="Do not invoke scripts/check_host_reach.py")
    args = parser.parse_args(argv)

    author = str(args.pr_author or "").strip().lower()
    if not args.force and author != ORION_LOGIN:
        print(f"orion_pr_sandbox_gate: skipped (author={author or 'unset'} != {ORION_LOGIN})")
        return 0

    base_sha = resolve_merge_base(REPO_ROOT, args.base)
    if not base_sha:
        msg = f"orion_pr_sandbox_gate: could not resolve merge-base with {args.base}"
        if args.require_base:
            print(f"FAIL: {msg}", file=sys.stderr)
            return 2
        print(f"WARN: {msg}; skipping diff check")
        return 0

    changed_paths, unified_diff = git_changed_paths_and_diff(REPO_ROOT, base_sha)
    violations = check_diff(changed_paths, unified_diff)

    if not args.skip_host_reach:
        hr_cmd = [sys.executable, str(REPO_ROOT / "scripts" / "check_host_reach.py")]
        if args.require_base:
            hr_cmd.append("--require-base")
        hr = subprocess.run(hr_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        if hr.returncode != 0:
            detail = (hr.stderr or hr.stdout or "").strip().splitlines()
            summary = detail[-1] if detail else f"exit {hr.returncode}"
            violations.append(Violation(rule="host_reach_gate", path="", detail=f"check_host_reach.py failed: {summary}"))

    if violations:
        for v in violations:
            print(v.format(), file=sys.stderr)
        print(f"orion_pr_sandbox_gate: {len(violations)} violation(s) found.", file=sys.stderr)
        return 1

    print(f"orion_pr_sandbox_gate: OK ({len(changed_paths)} changed file(s) checked against {base_sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
