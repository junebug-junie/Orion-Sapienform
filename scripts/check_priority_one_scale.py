#!/usr/bin/env python3
"""GPU priority one-scale gate (Step 1): priority matches the tier the market rule derives.

Every family in ``config/physiology/families.yaml`` declares a work ``priority``. The market
rule is an explicit ``bids:`` line, or ``bids_for(priority)`` when that line is absent. The
written ``tier`` must equal ``tier_for(rule)`` unless the family is on the disagreement
allowlist (issue #4414) and still disagrees. ``bids:`` is only legal on the two dated
exception families. ``config/gpu_pool.yaml`` ``priorities:`` must be ``scale.PRIORITIES``.
Tuple, list, and set literals that hold two or more priority words are refused outside
``orion/physiology/scale.py`` (tests, evals, and ``Literal[...]`` annotations are skipped).

``DISAGREEMENT_ALLOWLIST`` must not gain any name vs the copy on ``origin/main`` (a swap
still fails). ``BIDS_EXCEPTION_LIST`` may grow when the new entry has juniper + ref. The
first landing has no copy on main, so the disagreement growth comparison is skipped once.

Spec: docs/superpowers/specs/2026-12-02-gpu-priority-one-scale-design.md Step 1.
Structural only: YAML plus an AST scan, no live data. Run from the repo root:

    python3 scripts/check_priority_one_scale.py
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.physiology import scale  # noqa: E402

DEFAULT_FAMILIES = REPO_ROOT / "config" / "physiology" / "families.yaml"
DEFAULT_POOL = REPO_ROOT / "config" / "gpu_pool.yaml"
DEFAULT_VERBS = REPO_ROOT / "orion" / "cognition" / "verbs"
MARKET_RULES = frozenset({"never", "reserved", "open"})
PRIORITY_WORDS = frozenset(scale.PRIORITIES)
SCAN_ROOTS = ("orion", "services", "scripts")
NON_VERB_FILES = frozenset({"active.yaml"})
_MISSING = object()
# One AST walk per process. check() is called once per failing fixture in tests, and the
# tree under test does not change between those calls.
_LITERAL_CACHE: dict[str, list[str]] = {}

# Cleared 2026-12-04: Juniper took the design defaults on issue #4414. Must not gain entries vs main.
DISAGREEMENT_ALLOWLIST: dict[str, dict] = {}
# Families allowed to write bids:. Day letter bids:never is Juniper's Q2 default (issue #4414, 2026-12-04).
BIDS_EXCEPTION_LIST = {
    "aitown.session": {"juniper": "2026-10-23", "ref": "#4253"},
    "hub.retro_coplay": {"juniper": "2026-10-24", "ref": "#4253"},
    "orion_day.letter": {"juniper": "2026-12-04", "ref": "#4414"},
}


def check(
    repo_root: Path,
    families_path: Path | None = None,
    pool_path: Path | None = None,
    verbs_dir: Path | None = None,
    disagreement_allowlist: dict | None = None,
    bids_exception_list: dict | None = None,
) -> list[str]:
    """Error strings. Empty means the tree agrees with scale.py."""
    families_path = families_path or (repo_root / "config" / "physiology" / "families.yaml")
    pool_path = pool_path or (repo_root / "config" / "gpu_pool.yaml")
    verbs_dir = verbs_dir or (repo_root / "orion" / "cognition" / "verbs")
    if disagreement_allowlist is None:
        disagreement_allowlist = DISAGREEMENT_ALLOWLIST
    if bids_exception_list is None:
        bids_exception_list = BIDS_EXCEPTION_LIST

    errors: list[str] = []
    errors.extend(_allowlist_shape_errors(disagreement_allowlist))
    errors.extend(_bids_exception_shape_errors(bids_exception_list))
    families, load_errors = _load_families(families_path, repo_root)
    errors.extend(load_errors)
    if families is not None:
        errors.extend(_family_errors(families, disagreement_allowlist, bids_exception_list))
        errors.extend(_missing_bids_lines(families, bids_exception_list))
        errors.extend(_orphan_allowlist_entries(families, disagreement_allowlist))
        errors.extend(_verb_family_errors(verbs_dir, families, repo_root))
    errors.extend(_pool_errors(pool_path, repo_root))
    errors.extend(_literal_errors(repo_root))
    errors.extend(_growth_errors(repo_root))
    return errors


def _display(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _allowlist_shape_errors(allowlist: dict) -> list[str]:
    errors: list[str] = []
    for name, meta in allowlist.items():
        issue = meta.get("issue") if isinstance(meta, dict) else None
        if type(issue) is not int or issue < 1:
            errors.append(
                f"DISAGREEMENT_ALLOWLIST[{name}]: issue must be a positive int, got {issue!r}"
            )
    return errors


def _bids_exception_shape_errors(exceptions: dict) -> list[str]:
    errors: list[str] = []
    for name, meta in exceptions.items():
        juniper = meta.get("juniper") if isinstance(meta, dict) else None
        ref = meta.get("ref") if isinstance(meta, dict) else None
        juniper_ok = isinstance(juniper, str) and bool(juniper.strip())
        ref_ok = isinstance(ref, str) and bool(ref.strip())
        if not (juniper_ok and ref_ok):
            errors.append(f"BIDS_EXCEPTION_LIST[{name}]: juniper and ref must be non-empty")
    return errors


def _load_families(path: Path, repo_root: Path) -> tuple[dict | None, list[str]]:
    label = _display(path, repo_root)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return None, [f"{label}: YAML does not parse: {exc}"]
    except OSError as exc:
        return None, [f"{label}: {exc}"]
    if not isinstance(data, dict):
        return None, [f"{label}: not a YAML mapping"]
    families = data.get("families")
    if not isinstance(families, dict) or not families:
        return None, [f"{label}: families: must be a non-empty mapping"]
    return families, []


def _family_errors(families: dict, allowlist: dict, exceptions: dict) -> list[str]:
    errors: list[str] = []
    for name, body in families.items():
        if not isinstance(body, dict):
            errors.append(f"{name}: family body is not a mapping")
            continue
        priority, priority_ok, priority_errors = _priority(name, body)
        errors.extend(priority_errors)
        rule, rule_ok, rule_errors = _rule(name, body, priority, priority_ok, exceptions)
        errors.extend(rule_errors)
        if priority_ok and rule_ok and (priority, rule) not in scale.LEGAL_PAIRS:
            errors.append(f"{name}: ({priority}, {rule}) is not a legal pair")
        errors.extend(_tier_agreement(name, body, rule if rule_ok else None, allowlist))
    return errors


def _priority(name: str, body: dict) -> tuple[object, bool, list[str]]:
    if "priority" not in body:
        return None, False, [f"{name}: missing priority"]
    priority = body.get("priority")
    if priority not in scale.WORK_PRIORITIES:
        return priority, False, [
            f"{name}: priority {priority!r} is not a work priority "
            "(urgent and starved are lifts, not kinds of work)"
        ]
    return priority, True, []


def _rule(
    name: str, body: dict, priority: object, priority_ok: bool, exceptions: dict,
) -> tuple[object, bool, list[str]]:
    errors: list[str] = []
    if "bids" in body:
        rule = body.get("bids")
        if rule not in MARKET_RULES:
            errors.append(f"{name}: bids {rule!r} must be never, reserved, or open")
            rule_ok = False
        else:
            rule_ok = True
        if name not in exceptions:
            errors.append(f"{name}: bids: is set but family is not on BIDS_EXCEPTION_LIST")
        return rule, rule_ok, errors
    if not priority_ok:
        return None, False, errors
    return scale.bids_for(str(priority)), True, errors


def _tier_agreement(name: str, body: dict, rule: object, allowlist: dict) -> list[str]:
    if "tier" not in body or type(body.get("tier")) is not int:
        got = body.get("tier", _MISSING)
        shown = "missing" if got is _MISSING else repr(got)
        return [f"{name}: tier must be an int, got {shown}"]
    if rule is None:
        return []
    tier = body["tier"]
    expected = scale.tier_for(str(rule))
    matches = tier == expected
    on_list = name in allowlist
    if on_list and matches:
        return [
            f"{name}: stale disagreement allowlist "
            f"(tier {tier} matches tier_for({rule})={expected})"
        ]
    if not on_list and not matches:
        return [
            f"{name}: tier {tier} disagrees with tier_for({rule})={expected} "
            "and family is not on DISAGREEMENT_ALLOWLIST"
        ]
    return []


def _missing_bids_lines(families: dict, exceptions: dict) -> list[str]:
    errors: list[str] = []
    for name in exceptions:
        body = families.get(name)
        if not isinstance(body, dict) or "bids" not in body:
            errors.append(f"{name}: BIDS_EXCEPTION_LIST entry has no bids: line in families yaml")
    return errors


def _orphan_allowlist_entries(families: dict, allowlist: dict) -> list[str]:
    return [
        f"{name}: DISAGREEMENT_ALLOWLIST entry has no family row (stale; delete it)"
        for name in allowlist
        if name not in families
    ]


def _verb_family_errors(verbs_dir: Path, families: dict, repo_root: Path) -> list[str]:
    """Every verb physiology.family must exist in families.yaml, and its tier must match (Orion r3 Q2/Q3)."""
    if not verbs_dir.is_dir():
        return [f"{_display(verbs_dir, repo_root)}: verbs dir missing"]
    errors: list[str] = []
    for path in sorted(p for p in verbs_dir.glob("*.yaml") if p.name not in NON_VERB_FILES):
        rel = _display(path, repo_root)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            errors.append(f"{rel}: YAML does not parse: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        phys = data.get("physiology")
        if not isinstance(phys, dict):
            continue
        family = phys.get("family")
        tier = phys.get("tier")
        if not isinstance(family, str) or not family:
            errors.append(f"{rel}: physiology.family missing")
            continue
        body = families.get(family)
        if body is None:
            errors.append(f"{rel}: physiology.family {family!r} is not in families.yaml")
            continue
        if type(tier) is not int:
            errors.append(f"{rel}: physiology.tier must be an int, got {tier!r}")
            continue
        fam_tier = body.get("tier") if isinstance(body, dict) else None
        if fam_tier != tier:
            errors.append(
                f"{rel}: physiology.tier {tier} != families.yaml[{family}].tier {fam_tier}"
            )
    return errors


def _pool_errors(path: Path, repo_root: Path) -> list[str]:
    label = _display(path, repo_root)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [f"{label}: YAML does not parse: {exc}"]
    except OSError as exc:
        return [f"{label}: {exc}"]
    if not isinstance(data, dict):
        return [f"{label}: not a YAML mapping"]
    got = data.get("priorities")
    expected = list(scale.PRIORITIES)
    if got != expected:
        return [f"{label}: priorities {got!r} != scale.PRIORITIES {expected!r}"]
    return []


def _skip_scan(path: Path, repo_root: Path) -> bool:
    rel = path.relative_to(repo_root)
    if fnmatch.fnmatch(path.name, "test*.py"):
        return True
    if "tests" in rel.parts or "evals" in rel.parts:
        return True
    posix = rel.as_posix()
    if posix == "orion/physiology/scale.py":
        return True
    if posix == "scripts/check_priority_one_scale.py":
        return True
    return False


def _is_literal_value(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "Literal":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "Literal"


def _under_literal_subscript(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    current: ast.AST | None = node
    while current is not None:
        parent = parents.get(id(current))
        if isinstance(parent, ast.Subscript) and _is_literal_value(parent.value):
            return True
        current = parent
    return False


def _priority_words(node: ast.Tuple | ast.List | ast.Set) -> list[str]:
    words: list[str] = []
    for elt in node.elts:
        if (
            isinstance(elt, ast.Constant)
            and isinstance(elt.value, str)
            and elt.value in PRIORITY_WORDS
        ):
            words.append(elt.value)
    return words


def _literal_errors(repo_root: Path) -> list[str]:
    key = str(repo_root.resolve())
    cached = _LITERAL_CACHE.get(key)
    if cached is not None:
        return cached
    errors: list[str] = []
    files: list[Path] = []
    for root_name in SCAN_ROOTS:
        root = repo_root / root_name
        if not root.is_dir():
            continue
        files.extend(path for path in root.rglob("*.py") if not _skip_scan(path, repo_root))
    for path in sorted(files):
        errors.extend(_scan_file(path, repo_root))
    _LITERAL_CACHE[key] = errors
    return errors


def _scan_file(path: Path, repo_root: Path) -> list[str]:
    label = _display(path, repo_root)
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{label}: {exc}"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"{label}: does not parse: {exc}"]
    suspects = [
        (node, words)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and len(words := _priority_words(node)) >= 2
    ]
    if not suspects:
        return []
    # The parent map costs as much as the parse, and almost no file has a suspect.
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    errors: list[str] = []
    for node, words in suspects:
        if _under_literal_subscript(node, parents):
            continue
        kind = {ast.Tuple: "tuple", ast.List: "list", ast.Set: "set"}[type(node)]
        errors.append(
            f"{label}:{node.lineno}: {kind} literal holds priority words {tuple(words)}; "
            "import the set from orion.physiology.scale"
        )
    return errors


def _origin_main_source(repo_root: Path) -> tuple[str | None, list[str]]:
    """(source, errors). source is None and errors is empty when the script is not on main yet."""
    try:
        proc = subprocess.run(
            ["git", "show", "origin/main:scripts/check_priority_one_scale.py"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return None, [f"growth check: git show failed: {exc}"]
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        absent = "does not exist" in detail or "exists on disk, but not in" in detail
        if absent:
            return None, []
        return None, [
            "growth check: git show origin/main:scripts/check_priority_one_scale.py failed: "
            + detail
        ]
    return proc.stdout, []


def _dict_keys(source: str, name: str) -> set[str]:
    tree = ast.parse(source)
    found: set[str] | None = None
    for node in tree.body:
        value: ast.AST | None = None
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
        ):
            value = node.value
        if value is None:
            continue
        if not isinstance(value, ast.Dict):
            raise ValueError(f"{name} is not a dict literal")
        keys: set[str] = set()
        for key in value.keys:
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                raise ValueError(f"{name} has a non-string key")
            keys.add(key.value)
        found = keys
    if found is None:
        raise ValueError(f"{name} not found")
    return found


def _growth_errors(repo_root: Path) -> list[str]:
    """Fail when DISAGREEMENT_ALLOWLIST gains any name vs origin/main.

    A swap (add one, drop one) must fail: any new key is growth. Shrinks are fine.
    ``BIDS_EXCEPTION_LIST`` may grow when the new entry carries juniper + ref
    (shape check above); the design allows that list alone to grow.
    Compares the module constants, not a check() override. The first landing has
    no copy on main: print a note and skip.
    """
    source, git_errors = _origin_main_source(repo_root)
    if git_errors:
        return git_errors
    if source is None:
        print(
            "check_priority_one_scale: growth check skipped "
            "(scripts/check_priority_one_scale.py absent on origin/main)"
        )
        return []
    try:
        main_disagreement = _dict_keys(source, "DISAGREEMENT_ALLOWLIST")
    except (SyntaxError, ValueError) as exc:
        return [f"growth check: could not parse origin/main script: {exc}"]
    added = sorted(set(DISAGREEMENT_ALLOWLIST) - main_disagreement)
    if added:
        return [f"DISAGREEMENT_ALLOWLIST gained entries vs origin/main: {added}"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--families", type=Path, default=None)
    parser.add_argument("--pool", type=Path, default=None)
    args = parser.parse_args(argv)
    errors = check(REPO_ROOT, families_path=args.families, pool_path=args.pool)
    if errors:
        print(f"check_priority_one_scale: FAIL ({len(errors)} problem(s))", file=sys.stderr)
        for line in errors:
            print(f"  {line}", file=sys.stderr)
        return 1
    print("check_priority_one_scale: OK (priority equals derived tier, one list)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
