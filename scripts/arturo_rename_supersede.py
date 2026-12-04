#!/usr/bin/env python3
"""Arturo Sol → el Coco: update-style supersede of the four 2026-11-08 event rows.

Keeps each event (adoption, crate, nap, follow-up). Writes a successor whose
statement marks the name former, then calls ``apply_link`` with relation
``update`` so live recall drops the prior-name row and past-tense reads still
reach it. The 2026-11-27 rename row stays active. It is the "same dog" fact.
It is not used as the one pointer for all four events.

Statements are private. They are printed for the operator and written under
--dir (mode 700, files 600). They are not committed.

    # 1. Dry run. Writes nothing to the database.
    .venv/bin/python scripts/arturo_rename_supersede.py dry-run --dir /tmp/arturo-rename-supersede

    # 2. Apply the dry-run file, after reading pairs.md.
    .venv/bin/python scripts/arturo_rename_supersede.py apply --yes \
        --pairs /tmp/arturo-rename-supersede/pairs.jsonl

    # 3. Read-only audit.
    .venv/bin/python scripts/arturo_rename_supersede.py audit

Undo one pair with the generic pass (the superseded event is the same shape):

    .venv/bin/python scripts/memory_supersede_pass.py undo --old <OLD_ID> --new <NEW_ID> \
        --actor operator --note "put the Arturo wording back"

DSN: $ORION_PAGES_DSN, else services/orion-durable-runs/.env POSTGRES_URI with the
container host swapped for localhost:55432. Same as scripts/memory_supersede_pass.py.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.memory.episode.rename_alias import (  # noqa: E402
    ACTOR, CHECK_VERSION, EVENT_ROWS, REASON, RENAME_MEMORY_ID, ArturoPlan, PlanError,
    fold_inputs_two_dogs, plan_arturo_pairs, successor_memory_id,
)
from orion.memory.episode.supersede import SUPERSEDE_NAMESPACE, Link, apply_link  # noqa: E402
from scripts.memory_supersede_pass import default_dsn, private_dir, sha, write_private  # noqa: E402

DEFAULT_DIR = Path("/tmp/arturo-rename-supersede")

LOAD_SQL = """
SELECT memory_id::text AS memory_id, status, purpose, confirmation_state, voice,
       supersedes_memory_id::text AS supersedes_memory_id,
       invalid_reason, invalidated_by::text AS invalidated_by,
       occurred_at, created_at, episode_id, statement
FROM episode_memory
WHERE memory_id = ANY(%s::uuid[])
ORDER BY coalesce(occurred_at, created_at), memory_id
"""
NOV8_EXTRA_SQL = """
SELECT memory_id::text AS memory_id, purpose, left(statement, 160) AS statement
FROM episode_memory
WHERE status = 'active'
  AND statement ILIKE '%%arturo%%'
  AND coalesce(occurred_at, created_at) >= '2026-11-08 00:00:00+00'
  AND coalesce(occurred_at, created_at) < '2026-11-09 00:00:00+00'
  AND NOT (memory_id = ANY(%s::uuid[]))
ORDER BY memory_id
"""
INSERT_SUCCESSOR_SQL = """
INSERT INTO episode_memory (
    memory_id, episode_id, purpose, voice, channel, statement, occurred_at, stakes, stakes_reason,
    confirmation_state, strength, half_life_days, last_reinforced_at, reinforcement_count,
    due_after, expires_at, status, model_route, prompt_version, run_id, created_at, updated_at
)
SELECT %s, NULL, purpose, voice, channel, %s, %s, stakes, stakes_reason,
       confirmation_state, strength, half_life_days, last_reinforced_at, reinforcement_count,
       due_after, expires_at, 'active', %s, %s, %s, %s, %s
FROM episode_memory
WHERE memory_id = %s AND status = 'active' AND confirmation_state = 'auto'
ON CONFLICT (memory_id) DO NOTHING
"""
COPY_REFERENTS_SQL = """
INSERT INTO episode_memory_referent (memory_id, referent_key, role, node_id)
SELECT %s, referent_key, role, node_id
FROM episode_memory_referent WHERE memory_id = %s
ON CONFLICT DO NOTHING
"""
INSERT_CREATED_SQL = """
INSERT INTO episode_memory_event (event_id, memory_id, op, actor, episode_id, evidence, reason, created_at)
VALUES (%s, %s, 'created', %s, NULL, %s, %s, %s)
ON CONFLICT (event_id) DO NOTHING
"""
AUDIT_SQL = """
SELECT memory_id::text AS memory_id, status, purpose, confirmation_state,
       invalid_reason, invalidated_by::text AS invalidated_by,
       supersedes_memory_id::text AS supersedes_memory_id,
       statement
FROM episode_memory
WHERE memory_id = ANY(%s::uuid[])
ORDER BY coalesce(occurred_at, created_at), memory_id
"""
PAGE_SQL = """
SELECT memory_id::text AS memory_id, status, purpose, statement
FROM episode_memory
WHERE status = 'active'
  AND confirmation_state <> 'rejected'
  AND (purpose = 'about_juniper' OR (purpose = 'happened' AND statement ILIKE '%%juniper%%'))
  AND (statement ILIKE '%%arturo%%' OR statement ILIKE '%%el coco%%')
ORDER BY coalesce(occurred_at, created_at), memory_id
"""


def watched_ids() -> list[str]:
    ids = [RENAME_MEMORY_ID, *EVENT_ROWS]
    ids.extend(successor_memory_id(mid) for mid in EVENT_ROWS)
    return ids


def created_event_id(new_id: str) -> str:
    return str(uuid.uuid5(SUPERSEDE_NAMESPACE, f"former-name-created|{new_id}"))


class Progress:
    def __init__(self, path: Path, total: int) -> None:
        self.path, self.total, self.started = path, max(1, total), time.monotonic()
        self.done = self.errors = 0
        write_private(path, "")

    def line(self, title: str, anomalies: str = "") -> None:
        elapsed = time.monotonic() - self.started
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        pct = 100.0 * self.done / self.total
        msg = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {title} | {pct:5.1f}% | "
               f"ETA {eta:,.0f}s | {self.done}/{self.total} pairs | {rate:.2f}/s | errors {self.errors}"
               f"{' | ' + anomalies if anomalies else ''}\n")
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(msg)


def load_ids() -> list[str]:
    return watched_ids()


async def fetch_rows(conn: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cur = await conn.execute(LOAD_SQL, (load_ids(),))
    rows = [dict(r) for r in await cur.fetchall()]
    cur = await conn.execute(NOV8_EXTRA_SQL, (list(EVENT_ROWS),))
    extra = [dict(r) for r in await cur.fetchall()]
    return rows, extra


def build_plan(rows: list[dict[str, Any]], extra: list[dict[str, Any]]) -> ArturoPlan:
    if extra:
        ids = ", ".join(r["memory_id"] for r in extra)
        raise PlanError(f"unexpected active Arturo rows on 2026-11-08: {ids}")
    return plan_arturo_pairs(rows)


def render_pairs_md(plan: ArturoPlan) -> str:
    lines = ["# Arturo rename: before / after (DRY RUN)", ""]
    lines.append(f"Rename row kept active: `{plan.rename_id}`")
    lines.append("")
    lines.append(plan.rename_statement)
    lines.append("")
    lines.append(f"Pending: {len(plan.pending)}. Already linked: {len(plan.done)}.")
    lines.append("")
    for pair in plan.pairs:
        state = "PENDING" if pair in plan.pending else "ALREADY LINKED"
        lines.append(f"## {pair.label} ({state})")
        lines.append("")
        lines.append(f"- old `{pair.old_id}` purpose `{pair.purpose}`")
        lines.append(f"- new `{pair.new_id}` relation `update`")
        lines.append(f"- before: {pair.before}")
        lines.append(f"- after: {pair.after}")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_dry_files(out: Path, plan: ArturoPlan, rows: list[dict[str, Any]], *, two_dogs: bool) -> None:
    snap = []
    for row in rows:
        item = dict(row)
        for key in ("occurred_at", "created_at"):
            if item.get(key) is not None:
                item[key] = item[key].isoformat()
        snap.append(item)
    write_private(out / "snapshot.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in snap))
    payload = []
    for pair in plan.pending:
        payload.append({**pair.as_dict(), "old_sha": sha(pair.before), "new_sha": sha(pair.after)})
    write_private(out / "pairs.jsonl", "".join(json.dumps(p) + "\n" for p in payload))
    write_private(out / "pairs.md", render_pairs_md(plan))
    ba = out / "before_after.csv"
    with ba.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["memory_id", "role", "status_before", "statement"])
        for pair in plan.pairs:
            writer.writerow([pair.old_id, f"{pair.label}:before", "active" if pair in plan.pending else "superseded",
                             pair.before])
            writer.writerow([pair.new_id, f"{pair.label}:after", "would_insert" if pair in plan.pending else "active",
                             pair.after])
        writer.writerow([plan.rename_id, "rename:kept", "active", plan.rename_statement])
    os.chmod(ba, 0o600)
    report = [
        "# Arturo rename supersede (DRY RUN)", "",
        f"- Verdict: DRY RUN. {len(plan.pending)} pairs proposed; nothing written to the database.",
        f"- Already linked: {len(plan.done)}.",
        "- Mechanism: supersedes_memory_id via apply_link, relation update. Event text kept. Name marked former.",
        f"- page:juniper dog-name peers still two living names: {two_dogs}.",
        f"- Check version: {CHECK_VERSION}.", "",
        "## Files", "",
        "- pairs.md / pairs.jsonl: before and after statements.",
        "- before_after.csv, snapshot.jsonl, progress.log.", "",
        "## Next", "",
        "Read pairs.md. Then:", "",
        f"    .venv/bin/python scripts/arturo_rename_supersede.py apply --yes --pairs {out}/pairs.jsonl", "",
    ]
    write_private(out / "report.md", "\n".join(report) + "\n")


def print_plan(plan: ArturoPlan, *, two_dogs: bool) -> None:
    print(f"rename kept {plan.rename_id}")
    print(f"  {plan.rename_statement}")
    print(f"pending {len(plan.pending)} already_linked {len(plan.done)} "
          f"page_two_living_dogs {two_dogs}")
    for pair in plan.pairs:
        flag = "PENDING" if pair in plan.pending else "ALREADY"
        print(f"--- {pair.label} {flag}")
        print(f"old {pair.old_id} purpose {pair.purpose}")
        print(f"new {pair.new_id} relation update")
        print(f"before: {pair.before}")
        print(f"after:  {pair.after}")


async def page_two_dogs(conn: Any) -> bool:
    cur = await conn.execute(PAGE_SQL)
    rows = [dict(r) for r in await cur.fetchall()]
    return fold_inputs_two_dogs(rows)


async def cmd_dry_run(args: argparse.Namespace) -> int:
    import psycopg
    from psycopg.rows import dict_row

    out = private_dir(Path(args.dir))
    progress = Progress(out / "progress.log", 4)
    async with await psycopg.AsyncConnection.connect(args.dsn, row_factory=dict_row) as conn:
        await conn.execute("SET TRANSACTION READ ONLY")
        progress.line("loaded nothing yet")
        rows, extra = await fetch_rows(conn)
        two_dogs = await page_two_dogs(conn)
    try:
        plan = build_plan(rows, extra)
    except PlanError as exc:
        progress.errors += 1
        progress.done = 4
        progress.line("plan refused", anomalies=str(exc))
        raise SystemExit(str(exc)) from exc
    progress.done = 4
    progress.line("dry-run planned", anomalies=f"pending {len(plan.pending)}")
    write_dry_files(out, plan, rows, two_dogs=two_dogs)
    print_plan(plan, two_dogs=two_dogs)
    print(f"dry-run wrote {out} (nothing written to the database)")
    return 0


def read_pairs(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"no pairs file: {path} (run dry-run first)")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def pairs_match(plan: ArturoPlan, reviewed: list[dict[str, Any]]) -> Optional[str]:
    pending = {p.old_id: p for p in plan.pending}
    if {p.old_id for p in plan.pending} != {str(r["old_id"]) for r in reviewed}:
        return "pending set changed since dry-run; run dry-run again"
    for row in reviewed:
        pair = pending[str(row["old_id"])]
        if str(row.get("new_id")) != pair.new_id or str(row.get("after")) != pair.after:
            return f"{pair.label} after-statement changed since dry-run"
        if str(row.get("before")) != pair.before or sha(pair.before) != row.get("old_sha"):
            return f"{pair.label} before-statement changed since dry-run"
        if str(row.get("relation")) != "update":
            return f"{pair.label} is not an update link"
    return None


async def apply_one(conn: Any, pair: Any, *, plan: ArturoPlan, run_id: str, now: datetime) -> dict[str, Any]:
    from psycopg.types.json import Jsonb

    inserted = await conn.execute(
        INSERT_SUCCESSOR_SQL,
        (pair.new_id, pair.after, plan.rename_at, ACTOR, CHECK_VERSION, run_id, now, now, pair.old_id))
    await conn.execute(COPY_REFERENTS_SQL, (pair.new_id, pair.old_id))
    evidence = {"supersedes_memory_id": pair.old_id, "relation": "update", "label": pair.label,
                "check_version": CHECK_VERSION}
    await conn.execute(
        INSERT_CREATED_SQL,
        (created_event_id(pair.new_id), pair.new_id, ACTOR, Jsonb(evidence), REASON, now))
    link = Link(old_id=pair.old_id, new_id=pair.new_id, reason=REASON, relation="update",
                path="operator", check_version=CHECK_VERSION)
    allow = ("follow_up",) if pair.allow_purpose else ()
    written = await apply_link(conn, link, actor=ACTOR, now=now, allow_purposes=allow)
    if not written:
        raise RuntimeError(f"{pair.label} apply_link wrote nothing (successor insert rowcount={inserted.rowcount})")
    return written


async def cmd_apply(args: argparse.Namespace) -> int:
    import psycopg
    from psycopg.rows import dict_row

    if not args.yes:
        raise SystemExit("apply writes episode_memory. Re-run with --yes after reading the dry-run pairs.")
    reviewed = read_pairs(Path(args.pairs))
    out = private_dir(Path(args.pairs).parent)
    started = datetime.now(timezone.utc)
    run_id = f"arturo_rename:{started.strftime('%Y%m%dT%H%M%SZ')}:{uuid.uuid4().hex[:6]}"
    progress = Progress(out / "progress.log", len(reviewed))
    async with await psycopg.AsyncConnection.connect(args.dsn, row_factory=dict_row, autocommit=True) as conn:
        rows, extra = await fetch_rows(conn)
        try:
            plan = build_plan(rows, extra)
        except PlanError as exc:
            progress.errors += 1
            progress.line("plan refused", anomalies=str(exc))
            raise SystemExit(str(exc)) from exc
        if plan.pending and not reviewed:
            raise SystemExit("pairs file is empty but rows are still pending; run dry-run again")
        if plan.pending and (why := pairs_match(plan, reviewed)):
            raise SystemExit(why)
        if not plan.pending:
            progress.done = len(reviewed)
            progress.line("already linked")
            print("already linked; nothing to apply")
            await write_audit(conn, out)
            return 0
        async with conn.transaction():
            for pair in plan.pending:
                await apply_one(conn, pair, plan=plan, run_id=run_id, now=started)
                progress.done += 1
                progress.line(f"applied {pair.label}")
        await write_audit(conn, out)
    print(f"applied {len(plan.pending)} update links; audit {out}/audit.txt")
    return 0


async def write_audit(conn: Any, out: Path) -> None:
    cur = await conn.execute(AUDIT_SQL, (load_ids(),))
    rows = [dict(r) for r in await cur.fetchall()]
    lines = ["memory_id status purpose confirmation invalid_reason invalidated_by supersedes statement", ""]
    for row in rows:
        lines.append(
            f"{row['memory_id']} {row['status']} {row['purpose']} {row['confirmation_state']} "
            f"invalid_reason={row['invalid_reason']} invalidated_by={row['invalidated_by']} "
            f"supersedes={row['supersedes_memory_id']}")
        lines.append(f"  {row['statement']}")
    two = await page_two_dogs(conn)
    lines.append("")
    lines.append(f"page_juniper_two_living_dogs {two}")
    write_private(out / "audit.txt", "\n".join(lines) + "\n")
    print("\n".join(lines))


async def cmd_audit(args: argparse.Namespace) -> int:
    import psycopg
    from psycopg.rows import dict_row

    out = private_dir(Path(args.dir))
    async with await psycopg.AsyncConnection.connect(args.dsn, row_factory=dict_row) as conn:
        await conn.execute("SET TRANSACTION READ ONLY")
        await write_audit(conn, out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsn", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dry = sub.add_parser("dry-run", help="print before/after; write nothing to the database")
    dry.add_argument("--dir", default=str(DEFAULT_DIR))
    apply_p = sub.add_parser("apply", help="apply the dry-run pairs file")
    apply_p.add_argument("--pairs", required=True)
    apply_p.add_argument("--yes", action="store_true")
    audit = sub.add_parser("audit", help="print prior-name status and supersede links")
    audit.add_argument("--dir", default=str(DEFAULT_DIR))
    args = ap.parse_args()
    args.dsn = args.dsn or default_dsn()
    if args.cmd == "dry-run":
        return asyncio.run(cmd_dry_run(args))
    if args.cmd == "apply":
        return asyncio.run(cmd_apply(args))
    return asyncio.run(cmd_audit(args))


if __name__ == "__main__":
    raise SystemExit(main())
