"""Orion's projects card against a real Postgres: the real project and turn-record migrations, then both routes.

What a fake pool cannot show: that a step finds its own turn through the stored ids, and only its own. Skipped without
ORION_TEST_PG_URI (a throwaway database: the test makes and drops its own schema). CI: orion-sql-writer-tests.yml.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

NOW = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc)
PID = "proj_111111111111"
DONE, OPEN, OTHER = "intention-" + "a" * 16, "intention-" + "b" * 16, "intention-" + "c" * 16

# The run tables come from their real migration. harness_turn_trace has none (orion-sql-writer's model makes it), so
# this copy holds the columns the card reads and the test below checks them against that model.
TRACE_COLUMNS = {"correlation_id": "varchar PRIMARY KEY", "run_artifact": "jsonb", "updated_at": "timestamp"}


def test_the_turn_trace_copy_matches_the_real_model() -> None:
    model = (REPO_ROOT / "services/orion-sql-writer/app/models/harness_turn_trace.py").read_text()
    real = dict(re.findall(r"^    (\w+) = Column\((\w+)", model, re.MULTILINE))
    assert {c: real.get(c) for c in TRACE_COLUMNS} == {
        "correlation_id": "String", "run_artifact": "_JSONB", "updated_at": "DateTime"}


async def _run_sql(conn, name: str) -> None:
    body = re.sub(r"--[^\n]*", "", (REPO_ROOT / "services" / "orion-sql-db" / name).read_text())
    for stmt in body.split(";"):  # one at a time: CREATE INDEX CONCURRENTLY refuses a transaction
        if stmt.strip():
            await conn.execute(stmt)


async def _run(conn, run_id: str, corr: str, terminal, source: str = "project_step") -> None:
    request = {"correlation_id": corr, "brief": {"source": source, "quote_ref": "orion_project:" + PID,
                                                 "head_before": "c" * 40, "head_before_ok": True, "timeout_sec": 3600.0}}
    await conn.execute("INSERT INTO durable_admission_runs VALUES ($1, $2, $3, NULL, $4, $3)",
                       run_id, json.dumps(request), NOW - timedelta(minutes=30), terminal)


async def _event(conn, run_id: str, event: str, minutes_ago: int, **detail) -> None:
    await conn.execute("INSERT INTO durable_resource_events VALUES ($1, $2, $3, $4, $5)", uuid4().hex, run_id, event,
                       NOW - timedelta(minutes=minutes_ago), json.dumps({"detail": detail}))


def test_each_step_finds_its_own_turn_before_and_after_migration_v5(monkeypatch) -> None:
    asyncpg = pytest.importorskip("asyncpg")
    from scripts import projects_routes as pr

    async def prime(_now):
        return pr.parse_prime(None, None, None, _now)

    monkeypatch.setattr(pr, "_read_prime", prime)
    monkeypatch.setattr(pr, "_now", lambda: NOW)
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    schema = "orion_projects_card_" + uuid4().hex[:10]

    async def go() -> None:
        admin = await asyncpg.connect(DSN)
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2, server_settings={"search_path": schema})
        req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=pool)))
        try:
            assert (await pr.list_projects(req))["notes"] == ["orion_project_unavailable"]
            async with pool.acquire() as conn:
                for n in (1, 2, 3, 4):
                    await _run_sql(conn, f"manual_migration_orion_project_v{n}.sql")
                await conn.execute(
                    "INSERT INTO orion_project (project_id, title, why, status, workdir, opened_at, active_slot) "
                    "VALUES ($1, 'Ridge', 'map it', 'active', '/nowhere', $2, 1)", PID, NOW - timedelta(days=8))
                for i in range(pr.MAX_STEPS + 3):
                    await conn.execute(
                        "INSERT INTO orion_project_step (step_id, project_id, correlation_id, produced, artifact, note, "
                        "closed_at) VALUES ($1, $2, $3, $4, $5, 'n', $6)", f"step_{i:03}", PID, f"corr-{i}", i % 2,
                        "b" * 40 if i % 2 else None, NOW - timedelta(days=1, hours=i))
            body = await pr.list_projects(req)
            assert body["notes"] == ["durable_runs_unavailable"]
            (card,) = body["projects"]
            assert (card["step_count"], card["produced_count"], len(card["steps"])) == (53, 26, pr.MAX_STEPS)
            assert [s["step_id"] for s in card["steps"][:2]] == ["step_000", "step_001"]
            assert card["steps"][0]["plan_updated"] is None and card["steps"][0]["turn_link"] == "unknown"

            async with pool.acquire() as conn:
                await _run_sql(conn, "manual_migration_orion_project_v5.sql")
                await _run_sql(conn, "manual_migration_orion_record_v1.sql")
                await _run_sql(conn, "manual_migration_durable_resource_admission_v1.sql")
                await conn.execute(f"CREATE TABLE harness_turn_trace ({', '.join(f'{c} {t}' for c, t in TRACE_COLUMNS.items())})")
                await conn.execute("UPDATE orion_project_step SET review_verdict = 'stop' WHERE step_id = 'step_001'")
                await _run(conn, DONE, "corr-0", "completed")
                await _run(conn, OPEN, "corr-new", None)
                await _run(conn, OTHER, "corr-1", "completed", source="turn_promise")
                for run_id, turn, ago in ((DONE, "turn-try1", 29), (DONE, "turn-try2", 20), (OPEN, "turn-live", 9)):
                    await _event(conn, run_id, "run.started", ago, step_correlation_id=turn)
                await _event(conn, OPEN, "run.checkpoint_resume_failed", 1)  # must not hide run.started
                await _event(conn, DONE, "run.completed", 15)
                steps = [("system", "[0] system init"), ("assistant", "[1] assistant"),
                         ("Bash", "[2] assistant: tool_use Bash(command=ls)"), ("tool_progress", "[3] tool_progress: x")]
                for turn in ("turn-try1", "turn-try2", "corr-0", "someone-else"):
                    for i, (kind, text) in enumerate(steps):
                        await conn.execute("INSERT INTO orion_turn_step VALUES ($1, $2, $3, $4, '{}', $5)",
                                           turn, i, kind, f"{text} {turn}", NOW)
                await conn.execute("INSERT INTO harness_turn_trace VALUES ('turn-try2', $1, $2)",
                                   json.dumps({"final_text": "x" * (pr.REPLY_CHARS + 5)}), NOW.replace(tzinfo=None))

            body = await pr.list_projects(req)
            (card,) = body["projects"]
            assert body["notes"] == [] and card["review"]["verdict"] == "stop"
            assert card["state"]["code"] == "running" and "19:51 UTC" in card["state"]["text"]
            assert card["open_run"]["run_id"] == OPEN
            assert [(s["turn_link"], s["run_id"]) for s in card["steps"][:2]] == [("linked", DONE), ("none", None)]

            run = await pr.project_run(DONE, req)
            assert [t["turn_id"] for t in run["turns"]] == ["turn-try2", "turn-try1"]
            newest = run["turns"][0]
            assert [s["text"] for s in newest["steps"]] == ["Bash(command=ls) turn-try2"]
            assert (newest["recorded"], newest["readable"]) == (4, 1)
            assert (len(newest["reply"]["text"]), newest["reply"]["chars"]) == (pr.REPLY_CHARS, pr.REPLY_CHARS + 5)
            assert run["turns"][1]["reply"] is None
            live = await pr.project_run(OPEN, req)
            assert live["running"] is True and live["turns"][0]["recorded"] == 0
            async with pool.acquire() as conn:  # an urgent run takes its GPU: the wait lands right after the pause
                await _event(conn, OPEN, "run.preempted", 0.5)
                await _event(conn, OPEN, "run.waiting_resource", 0.4)
            (card,) = (await pr.list_projects(req))["projects"]
            assert card["state"]["code"] == "queued" and "for a more urgent run" in card["state"]["text"]
            with pytest.raises(Exception) as err:  # a promise carry is not a project step
                await pr.project_run(OTHER, req)
            assert getattr(err.value, "status_code", None) == 404
        finally:
            await pool.close()
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await admin.close()

    asyncio.run(go())
