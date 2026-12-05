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

    # 4. If a previous apply stored the rename moment as the successor's occurred_at,
    #    put each event's own time back. due_after and invalid_at are not touched.
    .venv/bin/python scripts/arturo_rename_supersede.py repair-occurred-at --yes \
        --dir /tmp/arturo-occurred-at-repair

    # 5. A rename stored as the dog ending ("is no more, and he has been renamed").
    #    Rewrites that one shape. Does not change confirmation_state.
    .venv/bin/python scripts/arturo_rename_supersede.py restate-death --yes \
        --dir /tmp/arturo-restate-death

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
    fold_inputs_two_dogs, plan_arturo_pairs, restate_rename_not_death, successor_memory_id,
    unexpected_living_arturo,
)
from orion.memory.episode.supersede import SUPERSEDE_NAMESPACE, Link, apply_link  # noqa: E402
from scripts.memory_supersede_pass import default_dsn, private_dir, sha, write_private  # noqa: E402

DEFAULT_DIR = Path("/tmp/arturo-rename-supersede")
RESTATE_DIR = Path("/tmp/arturo-restate-death")
RESTATE_REASON = "rename was stored as the dog ending; the dog was renamed"

LOAD_SQL = """
SELECT memory_id::text AS memory_id, status, purpose, confirmation_state, voice,
       supersedes_memory_id::text AS supersedes_memory_id,
       invalid_reason, invalidated_by::text AS invalidated_by,
       occurred_at, created_at, episode_id, statement
FROM episode_memory
WHERE memory_id = ANY(%s::uuid[])
ORDER BY coalesce(occurred_at, created_at), memory_id
"""
# Every active Arturo row, any date. The plan refuses one that still uses the name as living
# and is not the rename row, one of the four events, or a successor (see unexpected_living_arturo).
ARTURO_ACTIVE_SQL = """
SELECT memory_id::text AS memory_id, status, purpose, confirmation_state, statement
FROM episode_memory
WHERE status = 'active'
  AND statement ILIKE '%%arturo%%'
ORDER BY memory_id
"""
# episode_id stays NULL: apply_link refuses a pair that shares an episode_id, because siblings
# from one distill never retire each other. occurred_at and due_after are copied from the old
# row (the event). apply_one stages the rename moment onto occurred_at only for the apply_link
# call — an update's invalid_at is the new row's occurred_at — then puts the event time back.
INSERT_SUCCESSOR_SQL = """
INSERT INTO episode_memory (
    memory_id, episode_id, purpose, voice, channel, statement, occurred_at, stakes, stakes_reason,
    confirmation_state, strength, half_life_days, last_reinforced_at, reinforcement_count,
    due_after, expires_at, status, model_route, prompt_version, run_id, created_at, updated_at
)
SELECT %s, NULL, purpose, voice, channel, %s, occurred_at, stakes, stakes_reason,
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
    cur = await conn.execute(ARTURO_ACTIVE_SQL)
    extra = [dict(r) for r in await cur.fetchall()]
    return rows, extra


def build_plan(rows: list[dict[str, Any]], extra: list[dict[str, Any]]) -> ArturoPlan:
    unexpected = unexpected_living_arturo(extra, known_ids=watched_ids())
    if unexpected:
        ids = ", ".join(r["memory_id"] for r in unexpected)
        raise PlanError(f"unexpected active rows that still use Arturo as a living name: {ids}")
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
        (pair.new_id, pair.after, ACTOR, CHECK_VERSION, run_id, now, now, pair.old_id))
    await conn.execute(COPY_REFERENTS_SQL, (pair.new_id, pair.old_id))
    evidence = {"supersedes_memory_id": pair.old_id, "relation": "update", "label": pair.label,
                "check_version": CHECK_VERSION}
    await conn.execute(
        INSERT_CREATED_SQL,
        (created_event_id(pair.new_id), pair.new_id, ACTOR, Jsonb(evidence), REASON, now))
    # An update's invalid_at is the successor's occurred_at. The prior-name row stays true
    # until the rename, which is later than the event. Stage that moment only for this call.
    await conn.execute(
        "UPDATE episode_memory SET occurred_at = %s WHERE memory_id = %s",
        (plan.rename_at, pair.new_id))
    link = Link(old_id=pair.old_id, new_id=pair.new_id, reason=REASON, relation="update",
                path="operator", check_version=CHECK_VERSION)
    allow = ("follow_up",) if pair.allow_purpose else ()
    written = await apply_link(conn, link, actor=ACTOR, now=now, allow_purposes=allow)
    await conn.execute(
        """UPDATE episode_memory AS s
           SET occurred_at = coalesce(o.occurred_at, o.created_at)
           FROM episode_memory AS o
           WHERE s.memory_id = %s AND o.memory_id = %s""",
        (pair.new_id, pair.old_id))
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


REPAIR_DIR = Path("/tmp/arturo-occurred-at-repair")
REPAIR_SELECT_SQL = """
SELECT s.memory_id::text AS memory_id,
       o.memory_id::text AS old_id,
       s.occurred_at AS successor_occurred_at,
       coalesce(o.occurred_at, o.created_at) AS event_at,
       s.due_after AS successor_due_after,
       o.due_after AS old_due_after,
       o.invalid_at AS old_invalid_at,
       s.status AS successor_status,
       s.model_route AS model_route,
       s.prompt_version AS prompt_version,
       s.supersedes_memory_id::text AS supersedes,
       s.statement AS successor_statement
FROM episode_memory s
JOIN episode_memory o ON o.memory_id = s.supersedes_memory_id
WHERE s.memory_id = ANY(%s::uuid[])
ORDER BY s.memory_id
"""
REPAIR_UPDATE_SQL = """
UPDATE episode_memory AS s
SET occurred_at = coalesce(o.occurred_at, o.created_at),
    updated_at = %s
FROM episode_memory AS o
WHERE s.memory_id = %s
  AND o.memory_id = %s
  AND s.supersedes_memory_id = o.memory_id
  AND s.status = 'active'
  AND s.model_route = %s
  AND s.prompt_version = %s
  AND s.occurred_at IS DISTINCT FROM coalesce(o.occurred_at, o.created_at)
"""


def successor_ids() -> list[str]:
    return [successor_memory_id(mid) for mid in EVENT_ROWS]


def _iso(value: Any) -> str:
    return value.isoformat() if isinstance(value, datetime) else ""


def repair_blockers(rows: list[dict[str, Any]]) -> list[str]:
    """Why these rows are not the four already-applied former-name successors."""
    by_new = {successor_memory_id(old): old for old in EVENT_ROWS}
    found = {str(r["memory_id"]): r for r in rows}
    reasons = []
    for new_id, old_id in by_new.items():
        row = found.get(new_id)
        if row is None:
            reasons.append(f"missing successor {new_id}")
            continue
        if str(row.get("supersedes") or "") != old_id:
            reasons.append(f"{new_id} does not supersede {old_id}")
        if str(row.get("successor_status") or "") != "active":
            reasons.append(f"{new_id} status is {row.get('successor_status')}")
        if str(row.get("model_route") or "") != ACTOR or str(row.get("prompt_version") or "") != CHECK_VERSION:
            reasons.append(f"{new_id} was not written by {ACTOR} {CHECK_VERSION}")
        if row.get("event_at") is None:
            reasons.append(f"{new_id} has no event time to copy")
    extra = [mid for mid in found if mid not in by_new]
    if extra:
        reasons.append("unexpected ids: " + ", ".join(extra))
    return reasons


def _repair_snapshot(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        out.append({
            "memory_id": str(row["memory_id"]),
            "old_id": str(row["old_id"]),
            "occurred_at": _iso(row.get("successor_occurred_at")),
            "event_at": _iso(row.get("event_at")),
            "due_after": _iso(row.get("successor_due_after")),
            "old_due_after": _iso(row.get("old_due_after")),
            "old_invalid_at": _iso(row.get("old_invalid_at")),
        })
    return out


def write_repair_report(out: Path, before: list[dict[str, str]], after: list[dict[str, str]], *,
                        updated: int, errors: int) -> None:
    changed = {b["memory_id"]: b for b in before}
    lines = [
        "# Arturo successor occurred_at repair", "",
        f"- Verdict: {'REPAIRED' if updated else 'ALREADY ALIGNED'}.",
        f"- Rows updated: {updated}. Errors: {errors}.",
        "- due_after was not written. invalid_at on the prior-name row was not written.",
        "- Another pass: no, unless a later apply stages the rename moment again and fails before the restore.",
        "",
        "## Before / after", "",
    ]
    for row in after:
        prev = changed.get(row["memory_id"], {})
        lines.append(
            f"- `{row['memory_id']}` occurred_at {prev.get('occurred_at')} -> {row['occurred_at']} "
            f"(event {row['event_at']}); due_after {row['due_after']}; old invalid_at {row['old_invalid_at']}")
    lines.append("")
    lines.append(f"Files: {out}/snapshot.jsonl, before_after.csv, report.md, progress.log")
    write_private(out / "report.md", "\n".join(lines) + "\n")
    ba = out / "before_after.csv"
    with ba.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["memory_id", "old_id", "occurred_at_before", "occurred_at_after", "event_at",
                         "due_after", "old_due_after", "old_invalid_at"])
        after_by = {r["memory_id"]: r for r in after}
        for row in before:
            now = after_by.get(row["memory_id"], row)
            writer.writerow([row["memory_id"], row["old_id"], row["occurred_at"], now["occurred_at"],
                             now["event_at"], now["due_after"], now["old_due_after"], now["old_invalid_at"]])
    os.chmod(ba, 0o600)


async def _select_successors(conn: Any) -> list[dict[str, Any]]:
    cur = await conn.execute(REPAIR_SELECT_SQL, (successor_ids(),))
    return [dict(r) for r in await cur.fetchall()]


async def cmd_repair_occurred_at(args: argparse.Namespace) -> int:
    import psycopg
    from psycopg.rows import dict_row

    out = private_dir(Path(args.dir))
    progress = Progress(out / "progress.log", 4)
    async with await psycopg.AsyncConnection.connect(args.dsn, row_factory=dict_row, autocommit=True) as conn:
        before_rows = await _select_successors(conn)
        reasons = repair_blockers(before_rows)
        if reasons:
            progress.errors += 1
            progress.line("repair refused", anomalies="; ".join(reasons))
            raise SystemExit("repair refused: " + "; ".join(reasons))
        before = _repair_snapshot(before_rows)
        write_private(out / "snapshot.jsonl", "".join(json.dumps(r) + "\n" for r in before))
        needs = [r for r in before_rows if r["successor_occurred_at"] != r["event_at"]]
        if not args.yes:
            progress.done = 4
            progress.line("repair dry", anomalies=f"would_update {len(needs)}")
            print(f"repair dry-run: {len(needs)} successors still dated at the rename moment. Nothing written.")
            for row in before:
                print(f"{row['memory_id']} occurred_at {row['occurred_at']} event {row['event_at']} "
                      f"due_after {row['due_after']}")
            return 0
        now = datetime.now(timezone.utc)
        updated = 0
        async with conn.transaction():
            for row in needs:
                cur = await conn.execute(
                    REPAIR_UPDATE_SQL,
                    (now, row["memory_id"], row["old_id"], ACTOR, CHECK_VERSION))
                updated += cur.rowcount
                progress.done += 1
                progress.line(f"repaired {row['memory_id']}")
        progress.done = 4
        after_rows = await _select_successors(conn)
        after = _repair_snapshot(after_rows)
        still = [r for r in after if r["occurred_at"] != r["event_at"]]
        if still:
            progress.errors += 1
            progress.line("repair incomplete", anomalies=str(len(still)))
            raise SystemExit("repair did not align: " + ", ".join(r["memory_id"] for r in still))
        progress.line("repair done", anomalies=f"updated {updated}")
    write_repair_report(out, before, after, updated=updated, errors=progress.errors)
    print(f"repaired {updated} successor occurred_at values; report {out}/report.md")
    for row in after:
        print(f"{row['memory_id']} occurred_at {row['occurred_at']} due_after {row['due_after']} "
              f"old_invalid_at {row['old_invalid_at']}")
    return 0


DEATH_MISREAD_SQL = """
SELECT memory_id::text AS memory_id, status, confirmation_state, statement
FROM episode_memory
WHERE status = 'active'
  AND statement ILIKE '%%is no more%%'
  AND statement ILIKE '%%formerly named Arturo%%'
ORDER BY memory_id
"""
RESTATE_UPDATE_SQL = """
UPDATE episode_memory
SET statement = %s, updated_at = %s
WHERE memory_id = %s AND status = 'active' AND statement = %s
"""
RESTATE_EVENT_SQL = """
INSERT INTO episode_memory_event (event_id, memory_id, op, actor, episode_id, evidence, reason, created_at)
VALUES (%s, %s, 'restated', %s, NULL, %s, %s, %s)
ON CONFLICT (event_id) DO NOTHING
"""


def restate_event_id(memory_id: str) -> str:
    return str(uuid.uuid5(SUPERSEDE_NAMESPACE, f"rename-not-death|{memory_id}"))


def death_misreads(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Active rows whose statement is a rename written as the dog ending."""
    out = []
    for row in rows:
        before = " ".join(str(row.get("statement") or "").split())
        after = restate_rename_not_death(before)
        if after == before or str(row.get("status") or "active") != "active":
            continue
        out.append({
            "memory_id": str(row["memory_id"]),
            "confirmation_state": str(row.get("confirmation_state") or ""),
            "before": before,
            "after": after,
        })
    return out


async def cmd_restate_death(args: argparse.Namespace) -> int:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb

    out = private_dir(Path(args.dir))
    progress = Progress(out / "progress.log", 1)
    async with await psycopg.AsyncConnection.connect(args.dsn, row_factory=dict_row, autocommit=True) as conn:
        cur = await conn.execute(DEATH_MISREAD_SQL)
        rows = [dict(r) for r in await cur.fetchall()]
        pending = death_misreads(rows)
        write_private(out / "snapshot.jsonl", "".join(json.dumps(r) + "\n" for r in pending))
        if not args.yes:
            progress.done = 1
            progress.line("restate dry", anomalies=f"would_update {len(pending)}")
            print(f"restate dry-run: {len(pending)} row(s). Nothing written. confirmation_state is not changed.")
            for row in pending:
                print(f"{row['memory_id']} {row['confirmation_state']}")
                print(f"before: {row['before']}")
                print(f"after:  {row['after']}")
            return 0
        now = datetime.now(timezone.utc)
        updated = 0
        async with conn.transaction():
            for row in pending:
                cur = await conn.execute(
                    RESTATE_UPDATE_SQL, (row["after"], now, row["memory_id"], row["before"]))
                if cur.rowcount != 1:
                    progress.errors += 1
                    progress.line("restate skipped", anomalies=row["memory_id"])
                    continue
                await conn.execute(
                    RESTATE_EVENT_SQL,
                    (restate_event_id(row["memory_id"]), row["memory_id"], ACTOR,
                     Jsonb({"before_sha": sha(row["before"]), "after_sha": sha(row["after"]),
                            "confirmation_state": row["confirmation_state"]}),
                     RESTATE_REASON, now))
                updated += 1
                progress.line(f"restated {row['memory_id']}")
        progress.done = 1
        progress.line("restate done", anomalies=f"updated {updated}")
    print(f"restated {updated} row(s); report {out}/snapshot.jsonl. confirmation_state was not written.")
    return 0 if progress.errors == 0 else 1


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
    repair = sub.add_parser("repair-occurred-at",
                            help="put each successor's occurred_at back to its event; leave due_after")
    repair.add_argument("--dir", default=str(REPAIR_DIR))
    repair.add_argument("--yes", action="store_true")
    restate = sub.add_parser("restate-death",
                             help="rewrite a rename that was stored as the dog ending; leave confirmation_state")
    restate.add_argument("--dir", default=str(RESTATE_DIR))
    restate.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    args.dsn = args.dsn or default_dsn()
    if args.cmd == "dry-run":
        return asyncio.run(cmd_dry_run(args))
    if args.cmd == "apply":
        return asyncio.run(cmd_apply(args))
    if args.cmd == "repair-occurred-at":
        return asyncio.run(cmd_repair_occurred_at(args))
    if args.cmd == "restate-death":
        return asyncio.run(cmd_restate_death(args))
    return asyncio.run(cmd_audit(args))


if __name__ == "__main__":
    raise SystemExit(main())
