#!/usr/bin/env python3
"""Lived block budget check (spec 2026-12-02-lived-answers-gist-and-relevance-design.md, check 15).

Two numbers, no text:

1. Worst-case block size on a fixture: 7 gists of 200 characters and a 1,200-character full answer,
   rendered by the live renderer (`lived_gist_lines`). Pass: at most 3,000 characters.
2. Over the last ``--days`` (default 30) of `motor_boot` rows: how many would cross 80 percent of
   their model's window once the worst-case block is added. The model is the served model of the
   turn (`harness_turn_trace.run_artifact->>'fcc_served_model'`). Its window is the smallest
   per-slot window of any profile in `config/llm_profiles.yaml` that serves that model file
   (ctx_size / n_parallel tokens, 4 characters per token, `orion/fcc/context_budget.py`). Rows with
   no known model are checked against the smallest window of the known motor models. Read-only.
   Pass: zero rows.

Usage (repo root): python3 services/orion-cortex-exec/evals/run_lived_budget_check.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CHARS_PER_TOKEN = 4
SHARE = 0.80
BLOCK_MAX = 3000
DEFAULT_DB = os.environ.get("LIVED_EVAL_DATABASE_URL", "postgresql://postgres:postgres@localhost:55432/conjourney")
ROWS_SQL = """
SELECT t.model, (s.summary->>'prompt_char_len')::int AS chars
FROM cockpit_turn_sighting s
LEFT JOIN LATERAL (
  SELECT h.run_artifact->>'fcc_served_model' AS model FROM harness_turn_trace h
  WHERE h.correlation_id = s.correlation_id AND h.run_artifact ? 'fcc_served_model' LIMIT 1
) t ON true
WHERE s.stage = 'motor_boot' AND s.created_at > now() - make_interval(days => :days)
  AND s.summary ? 'prompt_char_len'
"""
QIDS = ("lived.alive", "lived.sentience_track", "lived.care", "lived.tend_to_think",
        "lived.who_matters", "lived.curiosity_gap", "lived.becoming")


def worst_case_block_chars() -> int:
    """7×200-char gists + a 1,200-char full answer under the longest live header.

    The near-tie header (`Closest of several…`) plus `, margin 0.013` is longer than the
    clear-pick header, so that is the measured worst case (Orion's PR #4348 round 3, Q4).
    """
    from orion.substrate.relational.adapters.self_definition_ctx import (
        NEAR_TIE_MARGIN,
        lived_gist_lines,
    )

    gists = [{"question_id": q, "gist": ("x" * 199) + ".", "written_at": "2026-12-03T00:00:00+00:00"} for q in QIDS]
    full = {
        "question_id": "lived.becoming",
        "text": "y" * 1200,
        "written_at": "2026-12-03T00:00:00+00:00",
        "margin": NEAR_TIE_MARGIN / 2,  # forces the longer near-tie header
        "full_cut": False,
    }
    lines = lived_gist_lines(gists, full)
    return len("\n".join(lines)) + 1  # +1: the newline that joins the block to the prompt


def _strings(node: Any) -> Iterable[str]:
    if isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str):
        yield node


def _engine_sections(node: Any) -> Iterable[dict]:
    """Every dict in a profile that sets ``ctx_size`` (the llamacpp / strata / vllm section). Its
    ``n_parallel`` is read from the same section, never from elsewhere in the profile."""
    if isinstance(node, dict):
        if "ctx_size" in node:
            yield node
        for v in node.values():
            yield from _engine_sections(v)
    elif isinstance(node, list):
        for v in node:
            yield from _engine_sections(v)


def model_windows_chars(models: Iterable[str], profiles: dict[str, Any]) -> dict[str, int]:
    """Smallest per-slot window, in characters, of any profile serving each model file."""
    out: dict[str, int] = {}
    for model in models:
        windows = []
        for prof in profiles.values():
            if not any(s in (model, f"{model}.gguf") for s in _strings(prof)):
                continue
            for section in _engine_sections(prof):
                if section.get("ctx_size"):
                    slots = section.get("n_parallel") or 1
                    windows.append(int(section["ctx_size"]) // int(slots) * CHARS_PER_TOKEN)
        if windows:
            out[model] = min(windows)
    return out


def tally(rows: Iterable[tuple[str | None, int]], windows: dict[str, int], block: int) -> dict[str, Any]:
    fallback = min(windows.values()) if windows else 0
    per: dict[str, dict[str, Any]] = {}
    for model, chars in rows:
        key = model if model in windows else (model or "no trace row")
        window = windows.get(model or "", fallback)
        rec = per.setdefault(key, {"rows": 0, "over_80pct": 0, "max_prompt": 0, "window_chars": window,
                                   "window_known": model in windows})
        rec["rows"] += 1
        rec["max_prompt"] = max(rec["max_prompt"], chars)
        rec["over_80pct"] += int(chars + block > SHARE * window)
    for rec in per.values():
        rec["max_plus_block_pct"] = round(100 * (rec["max_prompt"] + block) / rec["window_chars"], 1) if rec["window_chars"] else None
    return per


def main(argv: list[str] | None = None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--database-url", default=DEFAULT_DB)
    ap.add_argument("--block-only", action="store_true", help="only the fixture block size; no database")
    args = ap.parse_args(argv)
    block = worst_case_block_chars()
    report: dict[str, Any] = {"worst_case_block_chars": block, "block_pass": block <= BLOCK_MAX}
    if not args.block_only:
        from sqlalchemy import create_engine, text

        engine = create_engine(args.database_url)
        with engine.connect() as conn:
            rows = [(r[0], int(r[1] or 0)) for r in conn.execute(text(ROWS_SQL), {"days": args.days}).all()]
        engine.dispose()
        profiles = yaml.safe_load((REPO / "config" / "llm_profiles.yaml").read_text())["profiles"]
        windows = model_windows_chars({m for m, _ in rows if m}, profiles)
        per = tally(rows, windows, block)
        over = sum(rec["over_80pct"] for rec in per.values())
        report.update(days=args.days, motor_rows=len(rows), per_model=per, rows_over_80pct=over, rows_pass=over == 0)
    print(json.dumps(report, indent=2))
    return 0 if report["block_pass"] and report.get("rows_pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
