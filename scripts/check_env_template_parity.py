#!/usr/bin/env python3
"""Refuse to deploy a service whose live .env is behind its .env_example.

**Why this cannot be a CI gate.** `.env` is gitignored and machine-local, so no
GitHub workflow can ever see it. That is precisely why it rots: every merge
updates the committed `.env_example`, nothing updates the live `.env`, and the
deploy reports success either way. AGENTS.md section 17 has named a
`check_env_template_parity.py` for a long time; this is it, wired where it can
actually fire -- at deploy time, in `scripts/safe_docker_build.sh`, the single
chokepoint every bring-up already goes through.

**What it blocks, and what it deliberately does not.** The severity split is
measured, not assumed: run across all 84 services on 2026-09-05, 30 were behind
their template. A gate that blocks a third of all deploys gets bypassed on day
one, and a bypassed gate is worse than no gate -- so the two failure modes are
graded by whether existing tooling can already see them.

1. STRUCTURED DRIFT -> BLOCK. A key present in BOTH files, both values parsing
   as a JSON list or object, live copy MISSING MEMBERS the contract has. This is
   the case that motivated the script and the one every existing tool is blind
   to: `sync_local_env_from_example.py` adds whole missing KEYS and cannot see
   inside a value, so nothing in this repo could detect it. On 2026-09-05
   `orion-sql-writer`'s `.env` had `SQL_WRITER_SUBSCRIBE_CHANNELS` present but
   four channels short; `self_concept_history` and `self_knowledge_items` sat at
   0 rows while two merged PRs reported clean deploys. The key was there. The
   subscription was not. Exactly one service was in this state -- so blocking is
   precise, not noisy.

2. MISSING KEYS -> WARN, do not block. 29 services are missing at least one key,
   mostly infrastructure defaults (`HEARTBEAT_INTERVAL_SEC`, `NODE_NAME`,
   `ORION_BUS_URL`) that have code fallbacks. These are real and worth fixing,
   but `sync_local_env_from_example.py --all-keys <service>` adds ordinary
   missing keys while preserving existing values, so they
   are a backlog with an existing remedy rather than a reason to stop a deploy.
   Warning keeps them visible without training everyone to reach for the escape
   hatch.

3. A scalar value that simply DIFFERS -> allowed, silently. Local overrides are
   legitimate and routine: secrets, host-specific URLs, a deliberately tuned
   threshold. Blocking on those would make the gate pure noise.

Values are never printed. Structured drift reports only the missing member
names, and a missing key reports only its name -- so this is safe to run in a
log even when a template carries placeholder secrets.

Escape hatch, set consciously per command, never as a habit:

    ORION_ALLOW_ENV_DRIFT=1 scripts/safe_docker_build.sh <service> up -d

Exit 0 = parity holds (or nothing to compare). Exit 1 = drift that would ship a
service configured differently from its own contract.
"""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_local_env_from_example import main_worktree_root, parse_kv, structured_value as _structured  # noqa: E402

MAX_REPORTED = 8


def _missing_members(example_raw: str, local_raw: str) -> list[str]:
    ex, lo = _structured(example_raw), _structured(local_raw)
    if ex is None or lo is None or type(ex) is not type(lo):
        return []
    if isinstance(ex, list):
        return [str(m) for m in ex if m not in lo]
    return [str(k) for k in ex if k not in lo]


def _has_env_bytes(path: Path) -> bool:
    """A missing or empty env file is not a config. The governor cover is an empty file."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def check_service(service_dir: Path) -> tuple[list[str], list[str]]:
    """Return (blocking, warnings) for one service. Both empty = full parity."""
    example, local = service_dir / ".env_example", service_dir / ".env"
    if not example.is_file() or not _has_env_bytes(local):
        return [], []
    ex_kv, lo_kv = parse_kv(example), parse_kv(local)

    blocking: list[str] = []
    warnings: list[str] = []

    missing = sorted(k for k in ex_kv if k not in lo_kv)
    if missing:
        shown = ", ".join(missing[:MAX_REPORTED])
        more = f" (+{len(missing) - MAX_REPORTED} more)" if len(missing) > MAX_REPORTED else ""
        warnings.append(f"{len(missing)} key(s) missing from .env: {shown}{more}")

    for key in sorted(set(ex_kv) & set(lo_kv)):
        want = _structured(ex_kv[key])
        # A list <-> object swap stays a redefinition (not blocked); plain or broken text does not.
        if want is not None and _structured(lo_kv[key]) is None:
            kind = "list" if isinstance(want, list) else "object"
            blocking.append(f"{key} is not a JSON {kind} like the contract's value")
            continue
        gone = _missing_members(ex_kv[key], lo_kv[key])
        if gone:
            shown = ", ".join(gone[:MAX_REPORTED])
            more = f" (+{len(gone) - MAX_REPORTED} more)" if len(gone) > MAX_REPORTED else ""
            blocking.append(f"{key} is missing {len(gone)} entr(ies) the contract has: {shown}{more}")
    return blocking, warnings


def main() -> int:
    root = main_worktree_root()
    argv = [a for a in sys.argv[1:] if not a.startswith("-")]
    if argv:
        dirs = []
        for a in argv:
            d = root / "services" / a
            if not (d / ".env_example").is_file():
                # A service that exists only on this branch has no COMPLETE
                # directory in the primary checkout yet (2026-09-06,
                # orion-durable-runs): its .env_example AND its operator .env
                # both live in the worktree being deployed from. Checking
                # `d.is_dir()` alone was not enough -- a `.env` pre-positioned
                # in the primary checkout ahead of merge (this exact service,
                # this exact session) makes the directory exist with no
                # template inside it, which fell through as "0 compared,
                # PASS" instead of falling back. Check for the template file
                # itself, the thing this whole script exists to compare
                # against.
                local = Path.cwd() / "services" / a
                if (local / ".env_example").is_file():
                    print(f"env parity: {a} is new on this branch; comparing the worktree-local .env", file=sys.stderr)
                    d = local
                elif not d.is_dir():
                    print(f"env parity: no such service {d.name}", file=sys.stderr)
                    return 1
            dirs.append(d)
    else:
        dirs = sorted(p for p in (root / "services").iterdir() if p.is_dir())

    blocked: dict[str, list[str]] = {}
    warned: dict[str, list[str]] = {}
    compared = 0
    no_env: list[str] = []
    for d in dirs:
        if not _has_env_bytes(d / ".env") or not (d / ".env_example").is_file():
            # A blanket scan of every services/* directory silently skips
            # non-services here and always has -- fine. But when a service
            # was NAMED explicitly (the real deploy-time call, from
            # safe_docker_build.sh), a missing .env means there is nothing to
            # compare, which "PASS (N compared)" then reported identically to
            # genuine parity. Confirmed as the exact gap in the fallback added
            # for a branch-new service (2026-09-06, orion-durable-runs) whose
            # env is hand-bootstrapped outside the normal sync -- this is the
            # window where that bootstrap hasn't happened yet.
            if argv and not _has_env_bytes(d / ".env"):
                no_env.append(d.name)
            continue
        compared += 1
        blocking, warnings = check_service(d)
        if blocking:
            blocked[d.name] = blocking
        if warnings:
            warned[d.name] = warnings

    for name, items in sorted(warned.items()):
        for w in items:
            print(f"env parity WARN  {name}: {w}")
    if warned:
        remedy = shlex.join(["python", "scripts/sync_local_env_from_example.py",
                             "--all-keys", *sorted(warned)])
        print(f"env parity: {len(warned)} service(s) missing whole keys -- not blocking; "
              f"`{remedy}` adds ordinary missing keys and preserves existing values.")
        print("Protected NEVER_SYNC_KEYS (host addresses/secrets) require manual handling.")

    allowed = os.environ.get("ORION_ALLOW_ENV_DRIFT") == "1"

    if no_env:
        verdict = "ALLOWED by ORION_ALLOW_ENV_DRIFT=1" if allowed else "FAIL"
        print(f"env template parity: {verdict} -- {', '.join(sorted(no_env))} has no .env "
              f"at all -- there is nothing to compare, which is not the same as parity")
        if not allowed:
            print("Deliberate exception: ORION_ALLOW_ENV_DRIFT=1")
            return 1

    if not blocked:
        print(f"env template parity: PASS ({compared} service(s) compared)")
        return 0

    verdict = "ALLOWED by ORION_ALLOW_ENV_DRIFT=1" if allowed else "FAIL"
    print(f"env template parity: {verdict} -- {len(blocked)} service(s) have a "
          f"structured value short of its contract")
    for name, items in sorted(blocked.items()):
        for b in items:
            print(f"  {name}: {b}")
    if allowed:
        return 0
    print()
    print("A key that is PRESENT but short an entry deploys cleanly and then does nothing.")
    print("A plain sync does not look inside a value. From main, replace the key from its template:")
    print("  python3 scripts/sync_local_env_from_example.py --force-keys <KEY> --allow-untouched <service>")
    print("That drops host-only entries too; if the live value has any, edit the .env by hand.")
    print("Deliberate exception: ORION_ALLOW_ENV_DRIFT=1")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
