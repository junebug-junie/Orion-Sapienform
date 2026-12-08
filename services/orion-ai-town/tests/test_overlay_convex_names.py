"""Gate: no undeclared names in overlay/convex (issue #4702, PR #4688).

PR #4688 fixed `scenes.begin` calling `openPredictionRow` with `legal` and
`choice`, names that did not exist in that handler. Convex raised a
ReferenceError and rolled back every scene begin from 01:22 to 05:24 UTC on
2026-12-08. CI did not see it: it only grepped the .ts text.

This runs the real TypeScript compiler over every overlay .ts file with
`noResolve`. The upstream AI Town tree and Convex packages are not present,
so "cannot find module" (TS2307) and the types that would come from them are
ignored. What stays is the scope check: any identifier that no file, import,
or standard lib declares (TS2304 / TS2552 / TS2591) fails the gate. A self-test
plants one undeclared name in a copy so the gate cannot pass by not running.

Needs `tsc` on PATH or AITOWN_TEST_TSC. Skips without it unless
AITOWN_REQUIRE_TOOLS=1 (CI sets it).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_SERVICE = Path(__file__).resolve().parents[1]
_CONVEX = _SERVICE / "overlay" / "convex"

# Undeclared identifier codes: "Cannot find name", "... Did you mean",
# "... install type definitions for node".
# TS18004: undeclared name in a shorthand property, e.g. `({ legal })`.
_NAME_CODES = ("TS2304", "TS2552", "TS2591", "TS18004")

# The Convex runtime provides these. No "dom" lib: it would also declare browser
# globals (name, status, event, self, ...) that Convex lacks and hide a real
# undeclared name. @types/node is not installed here.
_AMBIENT = (
    "declare const process: any;\n"
    "declare const require: any;\n"
    "declare const fetch: any;\n"
    "declare const setTimeout: any;\n"
    "declare const clearTimeout: any;\n"
    "declare const AbortController: any;\n"
)


def _tsc() -> str:
    tsc = os.environ.get("AITOWN_TEST_TSC") or shutil.which("tsc")
    if not tsc:
        if os.environ.get("AITOWN_REQUIRE_TOOLS") == "1":
            pytest.fail("needs tsc (npm i -g typescript, or set AITOWN_TEST_TSC)")
        pytest.skip("needs tsc (npm i -g typescript, or set AITOWN_TEST_TSC)")
    return tsc


def _undeclared(tsc: str, root: Path, work: Path) -> list[str]:
    files = sorted(
        str(p) for p in root.rglob("*")
        if p.suffix in (".ts", ".tsx") and not p.name.endswith(".d.ts")
    )
    assert files, f"no .ts files under {root}"
    ambient = work / "ambient.d.ts"
    ambient.write_text(_AMBIENT)
    cfg = work / "tsconfig.json"
    cfg.write_text(json.dumps({
        "compilerOptions": {
            "noEmit": True,
            "noResolve": True,
            "skipLibCheck": True,
            "strict": False,
            "target": "es2022",
            "module": "esnext",
            "moduleResolution": "bundler",
            "lib": ["es2022"],
            "jsx": "preserve",
            "types": [],
        },
        "files": files + [str(ambient)],
    }))
    run = subprocess.run(
        [tsc, "-p", str(cfg), "--pretty", "false"],
        capture_output=True, text=True, cwd=work,
    )
    out = run.stdout + run.stderr
    # tsc must have actually checked the files: a config or CLI failure prints
    # no per-file diagnostics, which would otherwise read as "no bad names".
    # TS2307 ("cannot find module") is expected noise under noResolve.
    signal = "\n".join(line for line in out.splitlines() if "error TS2307" not in line)
    assert not re.search(r"error (TS5\d+|TS6\d+|TS18003):", signal), signal[:2000]
    return [line for line in out.splitlines() if re.search(r"error (%s):" % "|".join(_NAME_CODES), line)]


def test_overlay_convex_has_no_undeclared_names(tmp_path):
    bad = _undeclared(_tsc(), _CONVEX, tmp_path)
    assert not bad, "undeclared names in overlay/convex:\n" + "\n".join(bad)


def test_gate_catches_a_planted_undeclared_name(tmp_path):
    """Self-test: the PR #4688 bug shape (a bare undeclared name) must fail."""
    tsc = _tsc()
    copy = tmp_path / "convex"
    shutil.copytree(_CONVEX, copy)
    scenes = copy / "sim" / "scenes.ts"
    scenes.write_text(
        scenes.read_text()
        + "\nexport const __planted = () => legalPlanted4688.map((r: any) => r.id);\n"
    )
    work = tmp_path / "work"
    work.mkdir()
    bad = _undeclared(tsc, copy, work)
    assert any("legalPlanted4688" in line for line in bad), bad


def test_gate_catches_browser_only_globals(tmp_path):
    """Self-test: names only a browser declares (name, status) must fail too."""
    tsc = _tsc()
    copy = tmp_path / "convex"
    shutil.copytree(_CONVEX, copy)
    scenes = copy / "sim" / "scenes.ts"
    scenes.write_text(scenes.read_text() + "\nexport const __planted = () => name.length + status.length;\n")
    work = tmp_path / "work"
    work.mkdir()
    bad = _undeclared(tsc, copy, work)
    assert any("'name'" in line for line in bad) and any("'status'" in line for line in bad), bad
