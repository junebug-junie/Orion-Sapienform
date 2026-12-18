#!/usr/bin/env python3
"""Cover checkout secret files inside the harness governor.

The governor bind-mounts the checkout read-only at /repo and at
/mnt/scripts/Orion-Sapienform. Turns run as root, so file modes do not
hide a .env. This writes a compose override that lays one empty file over
every .env and .env.* on both of those paths. Docker applies the cover when
the container is created. A read returns nothing. .env_example stays visible.
~/.fcc/.env is not on these mounts and is left alone.

A secret file created after that moment stays visible until the next create.
The override is gitignored. scripts/safe_docker_build.sh regenerates it.
"""
from __future__ import annotations

import argparse
import errno
import os
import sys
from pathlib import Path

CONTAINER_ROOTS = ("/repo", "/mnt/scripts/Orion-Sapienform")
SERVICE_KEY = "harness-governor"
DEFAULT_CHECKOUT = Path("/mnt/scripts/Orion-Sapienform")
MOUNT_KEY = "HARNESS_REPO_MOUNT"
# .git is huge and holds no checkout secret files. __pycache__ is bytecode; one
# live directory is mode 700 and owned by root, so the deploy user cannot list
# it. A secret file is not stored there. Any other unlistable directory still
# refuses the start, so a hidden .env cannot be skipped in silence.
SKIP_DIRS = {".git", "__pycache__"}


def is_secret_env_name(name: str) -> bool:
    """True for .env and .env.* . Committed .env_example does not match."""
    return name == ".env" or name.startswith(".env.")


def secret_env_files(checkout: Path) -> list[str]:
    """Relative paths of secret env files. Never reads file contents."""
    root = checkout.resolve()
    if not root.is_dir():
        raise SystemExit(f"harness_secret_mounts: checkout is not a directory: {checkout}")
    found: list[str] = []

    def onerror(err: OSError) -> None:
        # A worktree deleted mid-walk is gone. An unlistable directory can hide
        # a secret file, so that still refuses the deploy.
        if err.errno == errno.ENOENT:
            return
        raise SystemExit(f"harness_secret_mounts: cannot list {err.filename}: {err.strerror}")

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=onerror):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if not is_secret_env_name(name):
                continue
            path = Path(dirpath) / name
            # Gone between listing the directory and stating the name.
            if path.is_dir() or not path.exists():
                continue
            rel = path.relative_to(root).as_posix()
            if _unsafe_rel(rel):
                raise SystemExit(f"harness_secret_mounts: refusing unusual path: {rel}")
            found.append(rel)
    found.sort()
    return found


def _unsafe_volume_token(text: str) -> bool:
    """True when the text would break compose's source:target:mode syntax."""
    return any(c in text for c in ':"\n\\') or ".." in Path(text).parts


def _unsafe_rel(rel: str) -> bool:
    return rel.startswith("/") or _unsafe_volume_token(rel)


def read_repo_mount(env_files: list[Path]) -> str | None:
    """Last HARNESS_REPO_MOUNT assignment across the env files. No other values leave this function."""
    found: str | None = None
    for path in env_files:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() != MOUNT_KEY:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            found = value
    return found


def render_override(rel_paths: list[str], blank: Path) -> str:
    blank_text = blank.resolve().as_posix()
    if not blank_text.startswith("/") or _unsafe_volume_token(blank_text):
        raise SystemExit(f"harness_secret_mounts: blank path is not a plain absolute path: {blank}")
    if not rel_paths:
        return f"services:\n  {SERVICE_KEY}: {{}}\n"
    lines = [f"services:", f"  {SERVICE_KEY}:", "    volumes:"]
    for rel in rel_paths:
        for root in CONTAINER_ROOTS:
            target = f"{root}/{rel}"
            lines.append(f'      - "{blank_text}:{target}:ro"')
    lines.append("")
    return "\n".join(lines)


def cover_targets(override_text: str) -> list[str]:
    """Container paths the override covers. The line is "blank:target:ro"."""
    targets: list[str] = []
    for raw in override_text.splitlines():
        line = raw.strip()
        if not line.startswith("- "):
            continue
        item = line[2:].strip()
        if len(item) >= 2 and item[0] == item[-1] and item[0] in {'"', "'"}:
            item = item[1:-1]
        parts = item.split(":")
        if len(parts) < 3:
            continue
        targets.append(parts[-2])
    return targets


def missing_cover_targets(override_text: str, destinations: list[str]) -> list[str]:
    """Cover paths from the override that the container's mount list does not have."""
    have = set(destinations)
    return [target for target in cover_targets(override_text) if target not in have]


def missing_checkout_roots(destinations: list[str]) -> list[str]:
    """Checkout mount targets that the merge dropped."""
    have = set(destinations)
    return [root for root in CONTAINER_ROOTS if root not in have]


def ensure_blank(blank: Path) -> None:
    blank.parent.mkdir(parents=True, exist_ok=True)
    blank.write_bytes(b"")
    blank.chmod(0o644)


def _blank_inside_checkout(blank: Path, checkout: Path) -> bool:
    blank_r = blank.resolve()
    checkout_r = checkout.resolve()
    return blank_r == checkout_r or checkout_r in blank_r.parents


def write_override(
    *,
    checkout: Path,
    blank: Path,
    out: Path,
) -> int:
    if _blank_inside_checkout(blank, checkout):
        raise SystemExit("harness_secret_mounts: blank file must sit outside the checkout")
    rels = secret_env_files(checkout)
    ensure_blank(blank)
    text = render_override(rels, blank)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    print(
        f"harness_secret_mounts: covering {len(rels)} secret file(s) "
        f"on {len(CONTAINER_ROOTS)} checkout mounts",
        file=sys.stderr,
    )
    return len(rels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=None)
    parser.add_argument("--env-file", action="append", default=[], type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blank", type=Path, required=False)
    parser.add_argument("--check-covered", action="store_true")
    args = parser.parse_args(argv)
    if args.check_covered:
        text = args.out.read_text(encoding="utf-8")
        destinations = [line.strip() for line in sys.stdin if line.strip()]
        targets = cover_targets(text)
        missing = missing_cover_targets(text, destinations)
        roots = missing_checkout_roots(destinations)
        if not targets or missing or roots:
            print(
                "harness_secret_mounts: secret-file cover check failed: "
                f"covers={len(targets)} missing={len(missing)} "
                f"checkout_mounts_absent={','.join(roots) or 'none'}",
                file=sys.stderr,
            )
            return 1
        print(
            f"harness_secret_mounts: secret-file cover is on the container "
            f"({len(targets)} mount(s))",
            file=sys.stderr,
        )
        return 0
    if args.blank is None:
        raise SystemExit("harness_secret_mounts: --blank is required when writing the override")
    if args.checkout is not None:
        checkout = args.checkout
    else:
        mount = read_repo_mount(args.env_file)
        checkout = Path(mount) if mount else DEFAULT_CHECKOUT
    write_override(checkout=checkout, blank=args.blank, out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
