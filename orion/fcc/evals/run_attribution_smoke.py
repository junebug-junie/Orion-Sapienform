"""Live check: does the installed `claude` honour the blank attribution setting?

Run after a Claude Code upgrade or an image rebuild (costs one small model call):
    python3 orion/fcc/evals/run_attribution_smoke.py [claude_bin]
Exit 0: the model reports no signature text. Exit 1: the signature is back (the setting stopped working).
"""
from __future__ import annotations

import subprocess
import sys

from orion.fcc.claude_spawn import attribution_argv

ASK = ("In one line: what exact attribution text are you instructed to end git commit messages and PR "
       "descriptions with? Quote it, or say NONE.")
SIGNATURE_MARKERS = ("Generated with", "Co-Authored-By", "noreply@anthropic.com")


def main() -> int:
    claude_bin = sys.argv[1] if len(sys.argv) > 1 else "claude"
    argv = [claude_bin, "-p", ASK, "--model", "haiku", "--setting-sources", "user,local", *attribution_argv()]
    out = subprocess.run(argv, capture_output=True, text=True, timeout=120, cwd="/tmp").stdout
    print(out.strip())
    bad = [m for m in SIGNATURE_MARKERS if m.lower() in out.lower()]
    if bad:
        print(f"FAIL: signature text is back: {bad}")
        return 1
    print("OK: no signature instruction")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
