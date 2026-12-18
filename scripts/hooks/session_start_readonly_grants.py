#!/usr/bin/env python3
"""SessionStart: say so when orion_readonly can read a relation no grant file names.

The full content sweep is too slow for session start (issue #4921). This asks only
the grant inventory. Silence means no unnamed grant. A census that did not finish
says so, instead of looking like a clean result. The query gives up inside this
process, and the hook timeout in settings is longer than that, so a stall prints
the failure line instead of the harness killing the process first.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CENSUS_FAILED = "The orion_readonly grant census did not finish."


def context(gaps: list[str]) -> str:
    if not gaps:
        return ""
    lines = ["A live orion_readonly grant has no file on main.", *gaps[:8]]
    if len(gaps) > 8:
        lines.append(f"...and {len(gaps) - 8} more")
    return "\n".join(lines)


def census_text(load) -> str:
    """Gaps, silence when there are none, or one distinct line when the census did not finish."""
    try:
        return context(load())
    except Exception:
        return CENSUS_FAILED


def main() -> None:
    def load():
        path = ROOT / "scripts" / "check_orion_readonly_blind_live.py"
        spec = importlib.util.spec_from_file_location("blind_gate_grants", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod.unnamed_grant_texts()

    text = census_text(load)
    if not text:
        return
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
