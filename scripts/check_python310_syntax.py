#!/usr/bin/env python3
"""Compile the code that runs in Python 3.10 images. Run it with a real Python 3.10: a newer one accepts what 3.10 refuses.

On 2026-12-24 a quote inside an f-string that 3.12 allows took Hub down at its start (PR #5882). Every test ran on 3.12.

  python3.10 scripts/check_python310_syntax.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The services whose image is Python 3.10, and the shared code they load.
FOLDERS = ("orion", "scripts", "services/orion-hub", "services/orion-whisper-tts", "services/orion-vision-*")


def problems(root: Path = ROOT, folders: tuple[str, ...] = FOLDERS) -> tuple[int, list[str]]:
    seen, bad = 0, []
    for pattern in folders:
        for folder in sorted(root.glob(pattern)):
            for path in sorted(folder.rglob("*.py")):
                seen += 1
                try:
                    compile(path.read_text(encoding="utf-8"), str(path), "exec")
                except SyntaxError as exc:
                    bad.append(f"{path.relative_to(root)}:{exc.lineno}: {exc.msg}")
    return seen, bad


def main() -> int:
    if sys.version_info[:2] != (3, 10):
        print(f"run this with Python 3.10, not {sys.version.split()[0]}: a newer one would pass what 3.10 refuses")
        return 2
    seen, bad = problems()
    print("\n".join(bad + [f"{seen} files, {len(bad)} that Python 3.10 can not read"]))
    return 1 if bad or not seen else 0


if __name__ == "__main__":
    raise SystemExit(main())
