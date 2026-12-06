#!/usr/bin/env python3
"""The rhythm gate: every loop period and every TemporalSourceKind is a clock, or exempt with a reason.

Spec R12 (docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md).
The registry is ``config/rhythm/clocks.yaml``. Structural only: YAML and git, no live data.

What it detects:

1. every period key in a tracked ``services/*/.env_example`` (the key ends in
   ``_TICK_SEC``, ``_INTERVAL_SEC``, ``_PERIOD_SEC``, ``_POLL_INTERVAL_SEC``, or the
   ``_SECONDS`` form of those) is some clock's ``configured_from`` or an exemption;
2. every ``TemporalSourceKind`` value is some clock's ``source.temporal_source_kind``
   or an exemption ``temporal_kind:<name>``;
3. an exemption whose key is gone (the env key is not in those files, or the kind
   is not a ``TemporalSourceKind``) is stale. An exemption that repeats a clock
   is stale too;
4. ``load_clock_registry`` itself. A loader error is a failure. A clock whose
   ``configured_sec`` sits outside its band is a failure too, unless it is in
   the 15 s–90 s hole on the reviewed side, the notes say the band is the live
   census band, or the notes already say the band is the measured median and
   the configured period is the poll.

Run from the repo root:

    python3 scripts/check_rhythm_registry.py
    python3 scripts/check_rhythm_registry.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.rhythm.bands import configured_band_problem  # noqa: E402

REGISTRY = "config/rhythm/clocks.yaml"
KIND_PREFIX = "temporal_kind:"
# Suffix of a loop period. POLL_INTERVAL is named because the plan names it;
# INTERVAL already matches that suffix.
_PERIOD_KEY = re.compile(r"(TICK|INTERVAL|PERIOD|POLL_INTERVAL)_SEC(ONDS)?$")
_ASSIGN = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


@dataclass(frozen=True)
class Placement:
    """One clock's band, configured period, and notes. The range check reads this."""

    clock_id: str
    band: int
    configured_sec: float | None
    notes: str


@dataclass(frozen=True)
class Inputs:
    """Everything the check reads, gathered once, so tests can plant a mutation."""

    env_keys: tuple[str, ...]
    temporal_kinds: tuple[str, ...]
    configured_from: frozenset[str]
    clock_kinds: frozenset[str]
    exemptions: Mapping[str, str]
    key_paths: Mapping[str, str] = field(default_factory=dict)
    placements: tuple[Placement, ...] = ()
    error: str | None = None


def is_period_key(key: str) -> bool:
    return _PERIOD_KEY.search(key) is not None


def period_keys_in_text(text: str) -> list[str]:
    """Period keys assigned in one env file. Comments and other keys are ignored."""
    found: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN.match(stripped)
        if match is None:
            continue
        key = match.group(1)
        if key not in seen and is_period_key(key):
            seen.add(key)
            found.append(key)
    return found


def _tracked_env_examples(root: Path) -> tuple[list[Path], str | None]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--", "services"],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"could not list tracked env examples: {exc}"
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        return [], f"could not list tracked env examples: git ls-files failed ({err or proc.returncode})"
    paths: list[Path] = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "surrogateescape")
        parts = rel.split("/")
        if len(parts) == 3 and parts[0] == "services" and parts[2] == ".env_example":
            paths.append(root / rel)
    return sorted(paths), None


def gather(root: Path | None = None) -> Inputs:
    root = root or REPO_ROOT
    from typing import get_args

    from orion.rhythm.registry import load_clock_registry
    from orion.schemas.temporal_self import TemporalSourceKind

    try:
        reg = load_clock_registry(root)
    except (OSError, yaml.YAMLError, ValueError) as exc:
        return Inputs(
            env_keys=(),
            temporal_kinds=(),
            configured_from=frozenset(),
            clock_kinds=frozenset(),
            exemptions={},
            error=f"clock registry failed to load: {exc}",
        )
    placements = tuple(
        Placement(c.id, c.band, c.configured_sec, c.notes)
        for c in reg.clocks.values()
    )
    paths, err = _tracked_env_examples(root)
    if err:
        return Inputs(
            env_keys=(),
            temporal_kinds=(),
            configured_from=frozenset(),
            clock_kinds=frozenset(),
            exemptions={},
            error=err,
        )
    key_paths: dict[str, str] = {}
    env_keys: list[str] = []
    for path in paths:
        rel = str(path.relative_to(root))
        for key in period_keys_in_text(path.read_text(encoding="utf-8", errors="replace")):
            if key not in key_paths:
                key_paths[key] = rel
                env_keys.append(key)
    env_keys.sort()
    kinds = sorted(get_args(TemporalSourceKind))
    configured = frozenset(c.configured_from for c in reg.clocks.values())
    clock_kinds = frozenset(
        c.source.temporal_source_kind
        for c in reg.clocks.values()
        if c.source.temporal_source_kind
    )
    return Inputs(
        env_keys=tuple(env_keys),
        temporal_kinds=tuple(kinds),
        configured_from=configured,
        clock_kinds=clock_kinds,
        exemptions=dict(reg.exemptions),
        key_paths=key_paths,
        placements=placements,
    )


def _split_exemptions(exemptions: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    env: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for key, reason in exemptions.items():
        if key.startswith(KIND_PREFIX):
            kinds[key[len(KIND_PREFIX):]] = reason
        else:
            env[key] = reason
    return env, kinds


def check(inp: Inputs | None = None) -> list[str]:
    """Problems found. Empty means the registry covers every loop period and every kind."""
    if inp is None:
        inp = gather()
    if inp.error:
        return [inp.error]
    errors: list[str] = []
    env_exempt, kind_exempt = _split_exemptions(inp.exemptions)
    for key in inp.env_keys:
        if key in inp.configured_from or key in env_exempt:
            continue
        where = inp.key_paths.get(key)
        where_bit = f" ({where})" if where else ""
        errors.append(
            f"env key {key!r}{where_bit} is a loop period in services/*/.env_example "
            f"and is not a clock or an exemption. "
            f"Fix: add a clock with configured_from: {key} in {REGISTRY}, "
            f"or add an exemption with a reason."
        )
    for kind in inp.temporal_kinds:
        if kind in inp.clock_kinds or kind in kind_exempt:
            continue
        errors.append(
            f"TemporalSourceKind {kind!r} is not a clock source and has no exemption. "
            f"Fix: set source.temporal_source_kind: {kind} on a clock in {REGISTRY}, "
            f"or add exemption {KIND_PREFIX}{kind} with a reason."
        )
    env_set = set(inp.env_keys)
    kind_set = set(inp.temporal_kinds)
    for key in sorted(inp.exemptions):
        reason = inp.exemptions[key]
        if not isinstance(reason, str) or not reason.strip():
            errors.append(
                f"exemption {key!r} has no reason. "
                f"Fix: write why it is not a clock in {REGISTRY}."
            )
            continue
        if key.startswith(KIND_PREFIX):
            name = key[len(KIND_PREFIX):]
            if name not in kind_set:
                errors.append(
                    f"exemption {key!r} is stale: TemporalSourceKind {name!r} does not exist. "
                    f"Fix: remove it from {REGISTRY}."
                )
            elif name in inp.clock_kinds:
                errors.append(
                    f"exemption {key!r} is stale: a clock already measures TemporalSourceKind {name!r}. "
                    f"Fix: remove the exemption from {REGISTRY}."
                )
            continue
        if key not in env_set:
            errors.append(
                f"exemption {key!r} is stale: it is not a loop period in services/*/.env_example. "
                f"Fix: remove it from {REGISTRY}."
            )
        elif key in inp.configured_from:
            errors.append(
                f"exemption {key!r} is stale: a clock already sets configured_from to it. "
                f"Fix: remove the exemption from {REGISTRY}."
            )
    for place in inp.placements:
        problem = configured_band_problem(
            place.clock_id, place.band, place.configured_sec, place.notes,
        )
        if problem:
            errors.append(problem)
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of prose")
    ap.add_argument("--root", type=Path, default=None, help="repo root (default: this checkout)")
    args = ap.parse_args(argv)
    root = args.root if args.root is not None else REPO_ROOT
    inp = gather(root)
    errors = check(inp)
    if args.json:
        json.dump({"ok": not errors, "errors": errors}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 1 if errors else 0
    if errors:
        print(f"check_rhythm_registry: FAIL ({len(errors)} problem(s))", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(
        f"check_rhythm_registry: OK ({len(inp.env_keys)} period keys, "
        f"{len(inp.temporal_kinds)} source kinds, "
        f"{len(inp.clock_kinds)} kinds on clocks, "
        f"{len(inp.exemptions)} exemptions)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
