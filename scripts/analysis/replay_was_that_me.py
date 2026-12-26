#!/usr/bin/env python3
"""W0 replay for wonders test 2, on the self-definitions that already exist.

Takes stored answers to "Who am I now?", and later asks a local model to write
two rivals: a bare answer (rival 2) and one from that day's life material
(rival 4). Scores them on readable prime choices that came after.

Hidden promise words are skipped. A score stays closed while
config/wonder_test.json has scores_opened false.

  .venv/bin/python scripts/analysis/replay_was_that_me.py --no-model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.evals.was_that_me import (  # noqa: E402
    Choice, days_needed, load_config, readable_only, read_choices, scores_may_open,
)

import replay_self_predicts_choices as nine  # noqa: E402

CONFIG = REPO / "config" / "wonder_test.json"
CALLER = "wonder-was-that-me"


def prepare_wonders(choices: Sequence[Choice], words: Sequence[Mapping[str, Any]]) -> list[Choice]:
    asked = readable_only(choices)
    # Reuse 9c's once-a-day and "words that stood before the choice", on readable rows only.
    nine_choices = [
        nine.Choice(c.choice_id, c.at, [{"key": o["key"], "text": o["text"], "kind": nine.kind_of({"key": o["key"], "text": o["text"]})} for o in c.options], c.picked)
        for c in asked
    ]
    prepared = nine.prepare(nine_choices, words)
    return [
        Choice(c.choice_id, c.at, [{"key": o["key"], "text": o["text"]} for o in c.options], c.picked,
               words_id=c.words_id, words=c.words, is_story=c.is_story, record=c.record, usual=c.usual)
        for c in prepared
    ]


def load_live() -> tuple[list[Choice], list[Mapping[str, Any]]]:
    import benchmark_understanding_prompt as bench
    _call, default_dsn = bench._live_tools()
    with bench.connect(default_dsn()) as conn:
        rows = conn.execute(nine.CHOICES_SQL).fetchall()
        words = conn.execute(nine.WORDS_SQL).fetchall()
    return read_choices(rows), words


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-model", action="store_true", help="count the choices, call nothing")
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)

    if args.no_model:
        choices, words = load_live()
        prepared = prepare_wonders(choices, words)
        days = len({c.day for c in prepared})
        payload: dict[str, Any] = {
            "rows": len(choices),
            "asked_about": len(prepared),
            "days": days,
            "took_none": sum(c.picked == "none" for c in prepared),
            "scores_opened": bool(cfg.get("scores_opened")),
        }
        if prepared and days:
            payload["sample"] = days_needed(readable=len(prepared), days=days, min_counted=int(cfg["min_counted"]))
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if not scores_may_open(cfg):
        raise SystemExit("scores stay closed until config/wonder_test.json sets scores_opened true")
    raise SystemExit("opening a wonders score is a later step, after the rivals are written")


if __name__ == "__main__":
    raise SystemExit(main())
