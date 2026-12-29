#!/usr/bin/env python3
"""Re-extract the Bonsai-vs-Q4 replay tasks from live Postgres, read-only.

Every query runs inside BEGIN READ ONLY with default_transaction_read_only=on (task picks:
orion/evals/model_replay/extract.py). A fresh extract holds private chat and this repo is public, so it
is only written outside any git checkout. The committed fixture
orion/evals/model_replay/fixtures/tasks.v1.jsonl has example text in place of private chat lines.

    PYTHONPATH=. .venv/bin/python scripts/extract_model_replay_fixture.py --out /somewhere/private/tasks.jsonl
    PYTHONPATH=. .venv/bin/python scripts/extract_model_replay_fixture.py --check

--check: build in memory and compare with the committed file; exit 1 on drift. The tasks in EXAMPLE_TEXT_TASKS
hold example text, so their message and stance prompt are not compared, only their other fields.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.evals.model_replay import extract  # noqa: E402
from orion.evals.model_replay.fixture import dump_tasks, load_tasks  # noqa: E402

PG_CONTAINER = "orion-athena-sql-db"
# Committed tasks whose chat lines are example text, so a fresh extract never matches them word for word.
EXAMPLE_TEXT_TASKS = frozenset({
    "curiosity-d4db8c2bacb4", "curiosity-5cdcc0713d21", "curiosity-96904c7bbe14", "curiosity-dc425159dfcc",
    "curiosity-a1ae2255da09", "curiosity-7a1d6378fd16", "curiosity-75218c32fc1a", "stance-curiosity-dc425159dfcc",
})


def in_git_checkout(path: Path) -> bool:
    """True inside any checkout or worktree (a worktree's .git is a file)."""
    return any((p / ".git").exists() for p in path.resolve().parents)


def comparable(task) -> dict:
    row = task.model_dump(mode="json")
    if task.task_id in EXAMPLE_TEXT_TASKS:
        row.pop("user_message"), row.pop("stance_prompt")
    return row


def ro_query(sql: str, container: str = PG_CONTAINER) -> list[dict]:
    """Rows as dicts, via psql in the DB container, inside a READ ONLY transaction."""
    # One row_to_json per line: JSON escapes newlines, so a line is exactly one row.
    script = f"BEGIN READ ONLY;\nSELECT row_to_json(t) FROM ({sql}) t;\nROLLBACK;\n"
    out = subprocess.run(
        ["docker", "exec", "-i", "-e", "PGOPTIONS=-c default_transaction_read_only=on", container,
         "psql", "-U", "postgres", "-d", "conjourney", "-X", "-At", "-v", "ON_ERROR_STOP=1", "-f", "-"],
        input=script, capture_output=True, text=True, check=True, timeout=120,
    ).stdout
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def _ids(values) -> str:
    return ",".join("'" + v.replace("'", "''") + "'" for v in values)


def build() -> list:
    cur_ids = [r[0] for r in extract.CURIOSITY_RUNS]
    ss_ids = [r[0] for r in extract.SELF_SENSE_SNAPSHOTS]
    rd_ids = [r[0] for r in extract.READING_RUNS]
    runs = ro_query(f"SELECT run_id, request, terminal FROM durable_admission_runs "
                    f"WHERE run_id IN ({_ids(cur_ids + ss_ids)})")
    by_id = {r["run_id"]: r for r in runs}
    reading = ro_query(
        f"SELECT DISTINCT ON (t.run_id) t.run_id, t.request_json, a.terminal FROM reading_durable_turn t "
        f"LEFT JOIN durable_admission_runs a USING (run_id) WHERE t.run_id IN ({_ids(rd_ids)}) "
        f"AND t.stage = 1 ORDER BY t.run_id, t.attempt")
    return extract.build_tasks(
        {k: by_id[k] for k in cur_ids if k in by_id},
        {k: by_id[k] for k in ss_ids if k in by_id},
        {r["run_id"]: r for r in reading},
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--check", action="store_true")
    what.add_argument("--out", type=Path, help="where to write the extract; refused inside a git checkout")
    args = ap.parse_args(argv)
    if args.out and in_git_checkout(args.out):
        print(f"refused: {args.out} is inside a git checkout, and a fresh extract holds private chat")
        return 2
    tasks = build()
    print(f"{len(tasks)} tasks: {extract.task_counts(tasks)}")
    if args.check:
        committed = {t.task_id: comparable(t) for t in load_tasks()}
        fresh = {t.task_id: comparable(t) for t in tasks}
        differ = sorted(k for k in committed.keys() | fresh.keys() if committed.get(k) != fresh.get(k))
        if differ:
            print(f"DRIFT: {len(differ)} tasks differ from a fresh extraction: {', '.join(differ)}")
            return 1
        print(f"fixture matches (text not compared in {len(EXAMPLE_TEXT_TASKS)} tasks with example text)")
        return 0
    dump_tasks(tasks, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
