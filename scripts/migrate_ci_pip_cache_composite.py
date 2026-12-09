#!/usr/bin/env python3
"""One-shot (idempotent) rewrite: setup-python -> setup-orion-python + pip cache paths.

Used to land the 2026-12-09 CI pip-cache composite. Safe to re-run: already-
migrated steps are left alone. Prefer editing workflows by hand for one-offs;
this script is the bulk migrator and a regression fixture for the rewrite rules.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
COMPOSITE = "./.github/actions/setup-orion-python"
FALLBACK_CACHE_PATH = "requirements-dev.txt"

# Generated install lists map back to the real file that keys the cache.
PATH_ALIASES = {
    "/tmp/hub-requirements.txt": "services/orion-hub/requirements.txt",
}

_SETUP_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)- uses: actions/setup-python@v\d+\n"
    r"(?:(?P=indent)  with:\n"
    r"(?P<with_body>(?:(?P=indent)    .+\n)*))?",
    re.MULTILINE,
)

# One pip install line can list several -r files; findall on the whole
# line must not stop after the first -r (non-overlapping search after
# "pip install" would miss the rest).
_PIP_INSTALL_LINE = re.compile(
    r"(?:python\s+-m\s+)?pip(?:3)?\s+install\b([^\n]*)",
)
_REQ_FLAG = re.compile(r"-r\s+(\S+)")


def _python_version(with_body: str | None) -> str:
    if not with_body:
        return "3.12"
    m = re.search(
        r"python-version:\s*[\"']?([^\"'\n#]+)",
        with_body,
    )
    return (m.group(1).strip() if m else "3.12")


def _job_tail_after(text: str, end: int, step_indent: str) -> str:
    """Rough job remainder: until a top-level key at column 0-2 or EOF.

    Good enough to find later pip install -r lines in the same job.
    """
    rest = text[end:]
    # Stop at next job key (2-space indent under jobs:) that is not a step.
    # Jobs look like `  name:` at indent 2. Steps are deeper.
    m = re.search(r"\n(?![ \t])", rest)  # blank-line-ish end of file section
    # Better: next line matching `  <jobid>:` at indent exactly 2, after a blank-ish boundary.
    # Simpler approach: take until we hit `\n  [a-zA-Z0-9_-]+:` that is a sibling job —
    # but steps never start at indent 2 with a bare key after jobs are nested...
    # Actually under `jobs:` each job is `  foo:`. Steps live at 4+ spaces.
    sibling = re.search(r"\n  [A-Za-z0-9_-]+:\s*(?:#.*)?\n", rest)
    if sibling:
        return rest[: sibling.start()]
    return rest


def _cache_paths_for_job(job_text: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for line_tail in _PIP_INSTALL_LINE.findall(job_text):
        for raw in _REQ_FLAG.findall(line_tail):
            path = raw.strip().strip("\"'")
            path = PATH_ALIASES.get(path, path)
            if path.startswith("/tmp/"):
                continue
            if path not in seen:
                seen.add(path)
                paths.append(path)
    if not paths:
        paths = [FALLBACK_CACHE_PATH]
    # Prefer stable order; put requirements-dev.txt last if present with others.
    if FALLBACK_CACHE_PATH in paths and len(paths) > 1:
        paths = [p for p in paths if p != FALLBACK_CACHE_PATH] + [FALLBACK_CACHE_PATH]
    return paths


def _render_replacement(indent: str, python_version: str, cache_paths: list[str]) -> str:
    lines = [
        f"{indent}- uses: {COMPOSITE}",
        f"{indent}  with:",
        f'{indent}    python-version: "{python_version}"',
    ]
    if len(cache_paths) == 1:
        lines.append(f"{indent}    cache-dependency-path: {cache_paths[0]}")
    else:
        lines.append(f"{indent}    cache-dependency-path: |")
        for path in cache_paths:
            lines.append(f"{indent}      {path}")
    return "\n".join(lines) + "\n"


def migrate_text(text: str) -> tuple[str, int]:
    if COMPOSITE in text and "actions/setup-python@" not in text:
        return text, 0

    out: list[str] = []
    pos = 0
    count = 0
    for match in _SETUP_BLOCK.finditer(text):
        out.append(text[pos : match.start()])
        indent = match.group("indent")
        version = _python_version(match.group("with_body"))
        job_tail = _job_tail_after(text, match.end(), indent)
        # Include the matched region's following install steps: use text from
        # match.start() so -r lines after this step are visible.
        cache_paths = _cache_paths_for_job(text[match.start() : match.end()] + job_tail)
        out.append(_render_replacement(indent, version, cache_paths))
        pos = match.end()
        count += 1
    out.append(text[pos:])
    return "".join(out), count


def migrate_file(path: Path, *, write: bool) -> int:
    original = path.read_text(encoding="utf-8")
    updated, count = migrate_text(original)
    if write and updated != original:
        path.write_text(updated, encoding="utf-8")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if any workflow still needs migration",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite workflow files in place",
    )
    args = parser.parse_args(argv)
    if not args.check and not args.write:
        parser.error("pass --write and/or --check")

    total = 0
    touched = []
    for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]):
        before = path.read_text(encoding="utf-8")
        count = migrate_file(path, write=args.write)
        after = path.read_text(encoding="utf-8") if args.write else migrate_text(before)[0]
        total += count
        if after != before:
            touched.append(path.name)
        elif count and "actions/setup-python@" in before:
            # count>0 means we would rewrite
            touched.append(path.name)

    if args.check:
        remaining = []
        for path in sorted(WORKFLOWS.glob("*.yml")):
            if re.search(r"^\s*- uses: actions/setup-python@", path.read_text(), re.M):
                remaining.append(path.name)
        if remaining:
            print("still direct setup-python:", ", ".join(remaining))
            return 1
        print(f"ok: no direct setup-python ({total} blocks would migrate / migrated)")
        return 0

    print(f"migrated {total} setup-python blocks across {len(touched)} files")
    for name in touched:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
