"""How handoffs went: one line per handoff, then a JSON summary per budget kind. Read-only.

For each `handoff` in the coordination log whose successor bound (a `session_bound` for its
spawn id), it reads the successor's transcript
(~/.claude/projects/*Orion-Sapienform*/<session>.jsonl) and prints:

- kind: the predecessor's budget kind at handoff (design, build, unknown, prime)
- prompts: typed prompts the predecessor used
- context: the predecessor's context share at handoff
- before_first_edit: typed prompts the successor spent before its first edit. The handoff
  prompt counts too when Claude Code records it as a typed turn (UNVERIFIED on a live
  successor). "none" means it never edited; "no transcript" means none was found.

The last number is the rework number that tunes the budgets: a successor that needs many
prompts before it can edit again lost context in the handoff.

    PYTHONPATH=. python orion/dev_universe/evals/run_handoff_eval.py [--state DIR] [--projects DIR]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.dev_universe.control.budget import counts_as_prompt, find_transcript  # noqa: E402
from orion.dev_universe.control.handoff import spawn_bindings  # noqa: E402
from orion.dev_universe.control.log import EventLog  # noqa: E402
from orion.dev_universe.snapshot import _EDIT_TOOLS  # noqa: E402


def prompts_before_first_edit(transcript: Path) -> int | None:
    """Typed prompts before the first edit tool call in the main thread, or None if it never edited."""
    prompts = 0
    with transcript.open("rb") as fh:
        for raw in fh:
            try:
                obj = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(obj, dict) or obj.get("isSidechain") is True:
                continue
            if obj.get("type") == "user" and counts_as_prompt(obj):
                prompts += 1
            elif obj.get("type") == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                content = msg.get("content")
                for item in content if isinstance(content, list) else []:
                    if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("name") in _EDIT_TOOLS:
                        return prompts
    return None


def rows(state: Path | str | None, projects: Path | str | None) -> list[dict[str, Any]]:
    events = EventLog(state).all()
    bound = spawn_bindings(events)
    out = []
    for h in events:
        if h.get("kind") != "handoff":
            continue
        succ = bound.get(h.get("spawn_id"))
        if not succ:
            continue
        path = find_transcript(succ, projects)
        out.append({"at": h.get("at"), "lineage": h.get("lineage"), "from_session": h.get("from_session"),
                    "successor": succ, "kind": h.get("budget_kind") or "unrecorded", "prompts": h.get("prompts"),
                    "context_tokens": h.get("context_tokens"),
                    "context_share": h.get("context_share"), "facts_source": h.get("facts_source"),
                    "window": h.get("window"), "reason": h.get("reason"), "context_latched": h.get("context_latched"),
                    "transcript": str(path) if path else None,
                    "before_first_edit": prompts_before_first_edit(path) if path else None})
    return out


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.fmean(xs), 3) if xs else None


def summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[dict]] = {}
    for r in items:
        by.setdefault(r["kind"], []).append(r)
    out = {}
    for kind, rs in sorted(by.items()):
        edited = [r["before_first_edit"] for r in rs if r["before_first_edit"] is not None]
        out[kind] = {"handoffs": len(rs), "with_transcript": sum(1 for r in rs if r["transcript"]),
                     "mean_prompts": _mean([r["prompts"] for r in rs]),
                     "with_context_tokens": sum(1 for r in rs if r["context_tokens"]),
                     "mean_context_share": _mean([r["context_share"] for r in rs]),
                     "mean_before_first_edit": _mean(edited),
                     "median_before_first_edit": statistics.median(edited) if edited else None,
                     "never_edited": sum(1 for r in rs if r["transcript"] and r["before_first_edit"] is None)}
    return out


def main(argv: list[str] | None = None, out=None) -> int:
    out = out or sys.stdout
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", default=None, help="the dev-universe state folder (default ~/.orion/dev-universe)")
    ap.add_argument("--projects", default=None, help="Claude Code projects folder (default ~/.claude/projects)")
    args = ap.parse_args(argv)
    items = rows(args.state, args.projects)
    for r in items:
        bfe = r["before_first_edit"] if r["before_first_edit"] is not None else ("none" if r["transcript"] else "no transcript")
        print(f"{r['at']} {r['kind']} prompts={r['prompts']} context_tokens={r['context_tokens']} share={r['context_share']} of {r['window']} "
              f"successor={str(r['successor'])[:8]} before_first_edit={bfe}", file=out)
    if not items:
        print("no handoff with a bound successor in the log", file=out)
    print(json.dumps(summary(items), indent=2, sort_keys=True), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
