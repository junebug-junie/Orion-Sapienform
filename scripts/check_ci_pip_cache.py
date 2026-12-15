#!/usr/bin/env python3
"""Gate for the CI pip-cache composites.

A workflow Python job may restore a pip download cache only when:

- every cache-dependency-path file exists at the workspace root
- those files are the requirements that job actually installs
  (a step ``working-directory`` is applied; ``/tmp/hub-requirements.txt``
  maps back to ``services/orion-hub/requirements.txt``)
- none of those requirements, and no inline ``pip install`` argument, is a
  fat wheel (torch, spacy, faster-whisper, transformers, opencv)
- a later step saves the cache, and that step does not run on pull_request

Pull-request caches live on ``refs/pull/N/merge`` and cannot warm main or
any other PR. Fat wheels are why one pull request already wrote 10.65 GB,
which is over GitHub's default 10 GB repository cache cap.

``--write`` rewrites workflow setup/save steps to match these rules.
It parses YAML for the decision and only replaces those step blocks, so
comments elsewhere stay put.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
SETUP_USES = "./.github/actions/setup-orion-python"
SAVE_USES = "./.github/actions/save-orion-pip-cache"
DIRECT_SETUP = "actions/setup-python@"

# Packages whose wheels made the first cut of this cache exceed 10 GB.
FAT_NAMES = (
    "torch",
    "torchvision",
    "faster-whisper",
    "spacy",
    "sentence-transformers",
    "transformers",
    "opencv-python",
)

PATH_ALIASES = {
    "/tmp/hub-requirements.txt": "services/orion-hub/requirements.txt",
}

_PIP_LINE = re.compile(r"\bpip(?:3)?\s+install\b([^\n]*)")
_REQ_FLAG = re.compile(r"-r\s+(\S+)")
_FLAG_WITH_VALUE = {
    "-r",
    "-c",
    "--requirement",
    "--constraint",
    "--index-url",
    "--extra-index-url",
    "-f",
    "--find-links",
    "-t",
    "--target",
}
_SETUP_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)- uses: \./\.github/actions/setup-orion-python\s*\n"
    r"(?:(?P=indent)  .+\n)*",
    re.MULTILINE,
)
_SAVE_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)- uses: \./\.github/actions/save-orion-pip-cache\s*\n"
    r"(?:(?P=indent)  .+\n)*",
    re.MULTILINE,
)
_JOB_HEADER = re.compile(r"^  [A-Za-z0-9_-]+:\s*(?:#.*)?$", re.MULTILINE)


@dataclass(frozen=True)
class SetupSpec:
    version: str
    cache: str  # "on" or "off"
    paths: tuple[str, ...]
    save: bool


def is_fat_name(name: str) -> bool:
    base = name.strip().lower()
    return any(base == fat or base.startswith(fat + "-") for fat in FAT_NAMES)


def _pkg_name(token: str) -> str:
    return re.split(r"[<>=!\[]", token.strip("\"'"), maxsplit=1)[0]


def install_segment_is_fat(segment: str) -> bool:
    tokens = segment.split()
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _FLAG_WITH_VALUE:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        if is_fat_name(_pkg_name(token)):
            return True
        index += 1
    return False


def file_is_fat(root: Path, rel: str) -> bool:
    path = root / rel
    if not path.is_file():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        if is_fat_name(_pkg_name(line)):
            return True
    return False


def _pip_code_lines(run: str) -> list[str]:
    lines = []
    for raw in str(run).splitlines():
        code = raw.split("#", 1)[0]
        if _PIP_LINE.search(code):
            lines.append(code)
    return lines


def resolve_req(raw: str, working_directory: str | None, root: Path) -> str:
    token = raw.strip().strip("\"'")
    token = PATH_ALIASES.get(token, token)
    if token.startswith(("http://", "https://")):
        return token
    if working_directory and not token.startswith("/") and "/" not in token:
        joined = str(Path(working_directory) / token)
        if (root / joined).is_file() or not (root / token).is_file():
            return joined
    return token


def _version_of(step: dict) -> str:
    version = (step.get("with") or {}).get("python-version", "3.12")
    return str(version)


def _paths_of(step: dict) -> list[str]:
    raw = (step.get("with") or {}).get("cache-dependency-path") or ""
    if not isinstance(raw, str):
        return []
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _cache_flag(step: dict) -> str:
    raw = (step.get("with") or {}).get("cache", "on")
    if raw is True or raw == "on":
        return "on"
    if raw is False or raw == "off":
        return "off"
    return str(raw)


def _uses(step: dict) -> str:
    uses = step.get("uses") or ""
    return uses if isinstance(uses, str) else ""


def spec_for_region(steps: list[dict], *, workflow_rel: str, root: Path, version: str) -> SetupSpec:
    """Decide cache on/off from the steps after one setup (until the next)."""
    paths: list[str] = []
    seen: set[str] = set()
    fat = False
    saw_install = False
    for step in steps:
        if not isinstance(step, dict):
            continue
        run = step.get("run")
        if not isinstance(run, str):
            continue
        working = step.get("working-directory")
        working_s = working if isinstance(working, str) and not working.startswith("${{") else None
        for code in _pip_code_lines(run):
            saw_install = True
            match = _PIP_LINE.search(code)
            segment = match.group(1) if match else ""
            if install_segment_is_fat(segment):
                fat = True
            for raw in _REQ_FLAG.findall(segment):
                rel = resolve_req(raw, working_s, root)
                if rel.startswith(("http://", "https://", "/tmp/")):
                    continue
                if rel not in seen:
                    seen.add(rel)
                    paths.append(rel)
                if file_is_fat(root, rel):
                    fat = True
    if "requirements-dev.txt" in paths and len(paths) > 1:
        paths = [p for p in paths if p != "requirements-dev.txt"] + ["requirements-dev.txt"]
    if fat or not saw_install:
        return SetupSpec(version=version, cache="off", paths=(), save=False)
    if not paths:
        paths = [workflow_rel]
    return SetupSpec(version=version, cache="on", paths=tuple(paths), save=True)


def _regions(steps: list[dict]) -> list[tuple[dict, list[dict]]]:
    """Each setup-orion-python step plus the steps that follow it until the next setup."""
    regions = []
    index = 0
    while index < len(steps):
        step = steps[index]
        if isinstance(step, dict) and _uses(step) == SETUP_USES:
            follow = []
            cursor = index + 1
            while cursor < len(steps) and not (
                isinstance(steps[cursor], dict) and _uses(steps[cursor]) == SETUP_USES
            ):
                follow.append(steps[cursor])
                cursor += 1
            regions.append((step, follow))
            index = cursor
            continue
        index += 1
    return regions


def check_workflow_text(text: str, rel: str, root: Path) -> list[str]:
    errors: list[str] = []
    try:
        doc = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        return [f"{rel}: YAML did not parse ({exc})"]
    if not isinstance(doc, dict):
        return [f"{rel}: workflow is not a mapping"]
    jobs = doc.get("jobs") or {}
    if not isinstance(jobs, dict):
        return errors
    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            continue
        steps = job.get("steps") or []
        if not isinstance(steps, list):
            continue
        for step in steps:
            if isinstance(step, dict) and _uses(step).startswith(DIRECT_SETUP):
                errors.append(
                    f"{rel}: job {job_name} calls {DIRECT_SETUP} directly; "
                    f"use {SETUP_USES}"
                )
        for setup, follow in _regions(steps):
            version = _version_of(setup)
            expected = spec_for_region(follow, workflow_rel=rel, root=root, version=version)
            flag = _cache_flag(setup)
            if flag != expected.cache:
                errors.append(
                    f"{rel}: job {job_name} cache is {flag}, want {expected.cache}"
                )
            actual_paths = _paths_of(setup)
            if expected.cache == "on":
                if actual_paths != list(expected.paths):
                    errors.append(
                        f"{rel}: job {job_name} cache-dependency-path is {actual_paths}, "
                        f"want {list(expected.paths)}"
                    )
                for path in actual_paths:
                    if not (root / path).is_file():
                        errors.append(f"{rel}: job {job_name} cache path does not exist: {path}")
                saves = [
                    step for step in follow
                    if isinstance(step, dict) and _uses(step) == SAVE_USES
                ]
                if len(saves) != 1:
                    errors.append(
                        f"{rel}: job {job_name} wants one {SAVE_USES} step after pip install, "
                        f"found {len(saves)}"
                    )
                else:
                    save = saves[0]
                    condition = str(save.get("if") or "")
                    if "github.event_name != 'pull_request'" not in condition:
                        errors.append(
                            f"{rel}: job {job_name} save step must skip pull_request"
                        )
                    if _paths_of(save) != list(expected.paths):
                        errors.append(
                            f"{rel}: job {job_name} save paths {_paths_of(save)} "
                            f"!= setup paths {list(expected.paths)}"
                        )
                    if str((save.get("with") or {}).get("python-version", "3.12")) != expected.version:
                        errors.append(f"{rel}: job {job_name} save python-version mismatch")
                    last_install = max(
                        (
                            i for i, step in enumerate(follow)
                            if isinstance(step, dict)
                            and isinstance(step.get("run"), str)
                            and _pip_code_lines(step["run"])
                        ),
                        default=-1,
                    )
                    save_at = follow.index(save)
                    if save_at < last_install:
                        errors.append(
                            f"{rel}: job {job_name} saves the pip cache before the last pip install"
                        )
            elif actual_paths:
                errors.append(
                    f"{rel}: job {job_name} has cache off but still sets cache-dependency-path"
                )
                for path in actual_paths:
                    if not (root / path).is_file():
                        errors.append(f"{rel}: job {job_name} cache path does not exist: {path}")
            if expected.cache == "off":
                stray = [
                    step for step in follow
                    if isinstance(step, dict) and _uses(step) == SAVE_USES
                ]
                if stray:
                    errors.append(f"{rel}: job {job_name} is cache off but still saves")
    return errors


def check_repo(root: Path | None = None) -> list[str]:
    root = root or ROOT
    errors: list[str] = []
    workflow_dir = root / ".github" / "workflows"
    if not workflow_dir.is_dir():
        return [f"missing {workflow_dir}"]
    for path in sorted([*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")]):
        rel = path.relative_to(root).as_posix()
        errors.extend(check_workflow_text(path.read_text(encoding="utf-8"), rel, root))
    return errors


def _render_paths(indent: str, paths: tuple[str, ...] | list[str]) -> list[str]:
    paths = list(paths)
    if len(paths) == 1:
        return [f"{indent}    cache-dependency-path: {paths[0]}"]
    lines = [f"{indent}    cache-dependency-path: |"]
    lines.extend(f"{indent}      {path}" for path in paths)
    return lines


def _render_setup(indent: str, spec: SetupSpec) -> str:
    lines = [
        f"{indent}- uses: {SETUP_USES}",
        f"{indent}  with:",
        f'{indent}    python-version: "{spec.version}"',
        f'{indent}    cache: "{spec.cache}"',
    ]
    if spec.cache == "on":
        lines.extend(_render_paths(indent, spec.paths))
    return "\n".join(lines) + "\n"


def _render_save(indent: str, spec: SetupSpec) -> str:
    lines = [
        f"{indent}- uses: {SAVE_USES}",
        f"{indent}  if: github.event_name != 'pull_request'",
        f"{indent}  with:",
        f'{indent}    python-version: "{spec.version}"',
    ]
    lines.extend(_render_paths(indent, spec.paths))
    return "\n".join(lines) + "\n"


def _specs_in_file_order(text: str, rel: str, root: Path) -> list[SetupSpec]:
    doc = yaml.safe_load(text) or {}
    specs: list[SetupSpec] = []
    for job in (doc.get("jobs") or {}).values():
        if not isinstance(job, dict):
            continue
        steps = job.get("steps") or []
        if not isinstance(steps, list):
            continue
        for setup, follow in _regions(steps):
            specs.append(
                spec_for_region(
                    follow,
                    workflow_rel=rel,
                    root=root,
                    version=_version_of(setup),
                )
            )
    return specs


def _region_end(text: str, setup_end: int) -> int:
    rest = text[setup_end:]
    cuts = []
    nxt = _SETUP_BLOCK.search(rest)
    if nxt:
        cuts.append(nxt.start())
    job = _JOB_HEADER.search(rest)
    if job:
        cuts.append(job.start())
    return setup_end + (min(cuts) if cuts else len(rest))


def _last_pip_install_end(text: str, region_start: int, region_end: int, indent: str) -> int | None:
    chunk = text[region_start:region_end]
    lines = chunk.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.startswith(f"{indent}- ")]
    if not starts:
        return None
    offsets = []
    cursor = region_start
    for line in lines:
        offsets.append(cursor)
        cursor += len(line)
    bounds = starts + [len(lines)]
    last = None
    for left, right in zip(bounds, bounds[1:]):
        body = "".join(lines[left:right])
        if any(_pip_code_lines(body)):
            last = offsets[right] if right < len(lines) else region_end
    return last


def align_workflow_text(text: str, rel: str, root: Path) -> str:
    specs = _specs_in_file_order(text, rel, root)
    text = _SAVE_BLOCK.sub("", text)
    matches = list(_SETUP_BLOCK.finditer(text))
    if len(matches) != len(specs):
        raise RuntimeError(
            f"{rel}: found {len(matches)} setup blocks in text but {len(specs)} in YAML"
        )
    pieces: list[str] = []
    cursor = 0
    for match, spec in zip(matches, specs):
        pieces.append(text[cursor:match.start()])
        pieces.append(_render_setup(match.group("indent"), spec))
        cursor = match.end()
    pieces.append(text[cursor:])
    text = "".join(pieces)

    matches = list(_SETUP_BLOCK.finditer(text))
    inserts: list[tuple[int, str]] = []
    for match, spec in zip(matches, specs):
        if not spec.save:
            continue
        end = _region_end(text, match.end())
        at = _last_pip_install_end(text, match.end(), end, match.group("indent"))
        if at is None:
            raise RuntimeError(f"{rel}: cache on but no pip install step to save after")
        inserts.append((at, _render_save(match.group("indent"), spec)))
    for at, block in sorted(inserts, key=lambda item: item[0], reverse=True):
        text = text[:at] + block + text[at:]
    return text


def align_repo(root: Path, *, write: bool) -> list[str]:
    changed = []
    workflow_dir = root / ".github" / "workflows"
    for path in sorted([*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")]):
        rel = path.relative_to(root).as_posix()
        original = path.read_text(encoding="utf-8")
        updated = align_workflow_text(original, rel, root)
        if updated != original:
            changed.append(rel)
            if write:
                path.write_text(updated, encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite workflows to match the gate")
    parser.add_argument("--check", action="store_true", help="exit 1 when a workflow drifts")
    args = parser.parse_args(argv)
    if not args.write and not args.check:
        parser.error("pass --check and/or --write")
    if args.write:
        changed = align_repo(ROOT, write=True)
        print(f"updated {len(changed)} workflows")
    errors = check_repo(ROOT)
    if errors:
        print("\n".join(errors))
        return 1
    print("ok: ci pip cache workflows match the gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
