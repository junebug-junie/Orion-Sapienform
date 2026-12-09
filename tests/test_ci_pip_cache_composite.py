"""Every CI Python job must use the shared pip-cache composite.

Until 2026-12-09, ~100 workflows called actions/setup-python with no
cache: pip, so almost every job re-downloaded wheels on a cold runner.
The composite (.github/actions/setup-orion-python) turns caching on once.
This gate keeps new workflows from silently going cold again.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
COMPOSITE = ROOT / ".github" / "actions" / "setup-orion-python" / "action.yml"
COMPOSITE_USES = "./.github/actions/setup-orion-python"

_DIRECT_SETUP = re.compile(
    r"^\s*- uses: actions/setup-python@",
    re.MULTILINE,
)
_COMPOSITE_USES = re.compile(
    r"^\s*- uses: \./\.github/actions/setup-orion-python\s*$",
    re.MULTILINE,
)
_CACHE_PATH = re.compile(
    r"cache-dependency-path:\s*(?:\||>|)\s*",
)


def test_composite_action_exists_and_enables_pip_cache():
    assert COMPOSITE.is_file(), f"missing composite at {COMPOSITE}"
    text = COMPOSITE.read_text(encoding="utf-8")
    assert "cache: pip" in text
    assert "actions/setup-python@v5" in text


def test_no_workflow_calls_setup_python_directly():
    bad = []
    for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]):
        text = path.read_text(encoding="utf-8")
        if _DIRECT_SETUP.search(text):
            bad.append(path.name)
    assert not bad, (
        "workflows must use ./.github/actions/setup-orion-python "
        f"(not actions/setup-python directly):\n" + "\n".join(bad)
    )


def test_composite_callers_set_cache_dependency_path():
    """Each composite use must name the files that key the pip cache."""
    bad = []
    for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]):
        text = path.read_text(encoding="utf-8")
        for match in _COMPOSITE_USES.finditer(text):
            # Look at the following `with:` block (until next list item at same indent).
            start = match.end()
            indent = re.match(r"^(\s*)-", match.group(0), re.M)
            step_indent = indent.group(1) if indent else "      "
            # Scan forward for cache-dependency-path before the next step at same indent.
            rest = text[start:]
            next_step = re.search(
                rf"^{re.escape(step_indent)}- ",
                rest,
                re.MULTILINE,
            )
            block = rest[: next_step.start()] if next_step else rest[:800]
            if not _CACHE_PATH.search(block):
                line = text[: match.start()].count("\n") + 1
                bad.append(f"{path.name}:{line}")
    assert not bad, (
        "setup-orion-python uses missing cache-dependency-path:\n" + "\n".join(bad)
    )


def test_at_least_one_workflow_uses_the_composite():
    hits = 0
    for path in WORKFLOWS.glob("*.yml"):
        if COMPOSITE_USES in path.read_text(encoding="utf-8"):
            hits += 1
    assert hits >= 1, "parser found no composite callers; the gate would be vacuous"
