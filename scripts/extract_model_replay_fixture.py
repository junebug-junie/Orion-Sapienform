#!/usr/bin/env python3
"""Re-extract the Bonsai-vs-Q4 replay tasks from live Postgres, read-only.

Every query runs inside BEGIN READ ONLY with default_transaction_read_only=on (task picks:
orion/evals/model_replay/extract.py). A fresh extract holds private chat and this repo is public, so it
is only written outside any git checkout.

    PYTHONPATH=. .venv/bin/python scripts/extract_model_replay_fixture.py --out /somewhere/private/tasks.jsonl
    PYTHONPATH=. .venv/bin/python scripts/extract_model_replay_fixture.py --check

--check: build in memory and compare with the committed orion/evals/model_replay/fixtures/tasks.v2.jsonl; exit 1
on drift. It names the tasks that differ and never prints their text. A task marked redacted uses
brackets in places, so its text and origin are not compared with the fresh ones. Its text must match the hash in
tasks.v2.replaced.json instead, and must not equal the fresh text.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.evals.model_replay import extract  # noqa: E402
from orion.evals.model_replay.fixture import REPLACED_TEXT_PATH, dump_tasks, load_tasks, text_sha256  # noqa: E402

PG_CONTAINER = "orion-athena-sql-db"


def in_git_checkout(path: Path) -> bool:
    """True inside any checkout or worktree (a worktree's .git is a file)."""
    return any((p / ".git").exists() for p in path.resolve().parents)


def comparable(task, text_differs: frozenset[str]) -> dict:
    """What a committed task and its fresh extract must agree on. ``text_differs`` = the committed "mixed" tasks."""
    row = task.model_dump(mode="json")
    if task.task_id in text_differs:
        for field in ("user_message", "stance_prompt", "origin", "redacted"):
            row.pop(field)
    return row


def replaced_text_problems(kept, fresh) -> list[str]:
    """The "mixed" tasks are exempt from the text compare, so each is watched on its own."""
    want = json.loads(REPLACED_TEXT_PATH.read_text(encoding="utf-8"))
    mixed = {t.task_id: t for t in kept if t.origin == "mixed"}
    live = {t.task_id: t for t in fresh}
    out = [f"{k}: listed in {REPLACED_TEXT_PATH.name} or marked mixed, not both" for k in sorted(want.keys() ^ mixed.keys())]
    for k, t in sorted(mixed.items()):
        if k in want and text_sha256(t) != want[k]:
            out.append(f"{k}: replaced text changed")
        if k in live and (t.user_message == live[k].user_message or t.stance_prompt == live[k].stance_prompt):
            out.append(f"{k}: marked mixed, but its text equals the fresh extract")
    return out


def ro_query(sql: str, container: str = PG_CONTAINER) -> list[dict]:
    """Rows as dicts, via psql in the DB container, inside a READ ONLY transaction."""
    # One row_to_json per line: JSON escapes newlines, so a line is exactly one row.
    script = f"BEGIN READ ONLY;\nSELECT row_to_json(t) FROM ({sql}) t;\nROLLBACK;\n"
    out = subprocess.run(
        ["docker", "exec", "-u", "postgres", "-i", "-e", "PGOPTIONS=-c default_transaction_read_only=on", container,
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
        kept = load_tasks()
        problems = replaced_text_problems(kept, tasks)
        mixed = frozenset(t.task_id for t in kept if t.origin == "mixed")
        committed = {t.task_id: comparable(t, mixed) for t in kept}
        fresh = {t.task_id: comparable(t, mixed) for t in tasks}
        if [t.task_id for t in kept] != [t.task_id for t in tasks]:
            problems.append("the task ids or their order differ from a fresh extraction")
        differ = sorted(k for k in committed.keys() | fresh.keys() if committed.get(k) != fresh.get(k))
        if differ:
            fields = sorted({f for k in differ if k in committed and k in fresh
                             for f in committed[k] if committed[k][f] != fresh[k].get(f)})
            problems.append(f"{len(differ)} tasks differ from a fresh extraction (fields: {', '.join(fields) or 'none in common'};"
                            f" stance_prompt is rendered with today's template): {', '.join(differ)}")
        if problems:
            print("DRIFT: " + "; ".join(problems))
            return 1
        print(f"fixture matches ({len(mixed)} redacted tasks checked by hash)")
        return 0
    dump_tasks(tasks, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
