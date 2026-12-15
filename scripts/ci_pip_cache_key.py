#!/usr/bin/env python3
"""Hash cache-dependency-path into a GitHub Actions cache key.

Writes `key=` and `prefix=` to $GITHUB_OUTPUT (or stdout when that env var
is unset). The key is an exact match only: no prefix restore. A partial
restore would copy a large wheel cache into a new key and blow the 10 GB
repo cap.

Exits non-zero when a listed path is missing, so a typo fails the job
instead of silently hashing some other file.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


class CacheKeyError(SystemExit):
    """Missing or empty cache-dependency-path. SystemExit so a CI step fails."""


def compute_key(paths: list[str], *, python_version: str, runner_os: str, runner_arch: str) -> tuple[str, str]:
    if not paths:
        raise CacheKeyError("cache-dependency-path is empty")
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise CacheKeyError(
            "cache-dependency-path files not found (hashed from the workspace "
            "root, not a step working-directory): " + ", ".join(missing)
        )
    digest = hashlib.sha256()
    for rel in paths:
        digest.update(rel.encode())
        digest.update(b"\0")
        digest.update(Path(rel).read_bytes())
    prefix = f"orion-pip-v1-{runner_os}-{runner_arch}-py{python_version}-"
    return prefix + digest.hexdigest(), prefix


def main() -> int:
    paths = [ln.strip() for ln in os.environ.get("CACHE_PATHS", "").splitlines() if ln.strip()]
    try:
        key, prefix = compute_key(
            paths,
            python_version=os.environ.get("PYTHON_VERSION", "3.12"),
            runner_os=os.environ.get("RUNNER_OS", "Linux"),
            runner_arch=os.environ.get("RUNNER_ARCH", "X64"),
        )
    except CacheKeyError as exc:
        print(exc.code if isinstance(exc.code, str) else exc, file=sys.stderr)
        return 1
    line = f"key={key}\nprefix={prefix}\n"
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as fh:
            fh.write(line)
    else:
        sys.stdout.write(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
