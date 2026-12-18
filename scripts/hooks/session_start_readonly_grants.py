#!/usr/bin/env python3
"""SessionStart: say so when orion_readonly can read a relation no grant file names.

The full content sweep is too slow for session start (issue #4921). This asks only
the grant inventory. A database that cannot be read prints nothing.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def context(gaps: list[str]) -> str:
    if not gaps:
        return ""
    lines = ["A live orion_readonly grant has no file on main.", *gaps[:8]]
    if len(gaps) > 8:
        lines.append(f"...and {len(gaps) - 8} more")
    return "\n".join(lines)


def main() -> None:
    try:
        path = ROOT / "scripts" / "check_orion_readonly_blind_live.py"
        spec = importlib.util.spec_from_file_location("blind_gate_grants", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        text = context(mod.unnamed_grant_texts())
    except Exception:
        return
    if not text:
        return
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
