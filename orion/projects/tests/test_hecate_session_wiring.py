"""Wiring tests for Part 3 Hecate sessions: project_step, project_choice, Hub routing, dig, SQL migration."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.dig import project as dig_project
from orion.prime.intention_sources import project_choice, project_step
from orion.schemas.intention import IntentionOrderV1, IntentionSourceV1

REPO_ROOT = Path(__file__).resolve().parents[3]
T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def test_migration_v7_and_grants_exist():
    mig = (REPO_ROOT / "services/orion-sql-db/manual_migration_orion_project_v7.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS orion_project_session" in mig
    assert "ORION-MIGRATION-REQUIRED-BY:" in mig
    assert "GRANT " not in mig

    ro_grant = (REPO_ROOT / "scripts/sql/2026-12-20_grant_orion_readonly_project_session.sql").read_text(encoding="utf-8")
    assert "REVOKE SELECT ON public.orion_project_session FROM orion_readonly" in ro_grant
    assert "GRANT SELECT (" in ro_grant

    rw_grant = (REPO_ROOT / "scripts/sql/2026-12-20_grant_orion_durable_runs_project_session.sql").read_text(encoding="utf-8")
    assert "TO orion_durable_runs" in rw_grant
    assert "TO orion_hub" in rw_grant
    assert "TO orion_mind" in rw_grant
    assert "GRANT SELECT ON public.closet_env_sample TO orion_durable_runs" in rw_grant
    assert "GRANT SELECT ON public.orion_project_idea TO orion_durable_runs" in rw_grant


def test_project_step_adapt_sets_needs_hecate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    workdir = tmp_path / "proj_1"
    workdir.mkdir()
    row = {
        "project_id": "proj_1",
        "title": "Big reasoning test",
        "why": "needs 70B",
        "status": "active",
        "workdir": str(workdir),
        "opened_at": T0,
        "closed_at": None,
        "needs_hecate": "yes — needs 70B model",
    }
    src = project_step.adapt("project:proj_1", row, why="take a step", now=T0)
    assert isinstance(src, IntentionSourceV1)
    assert src.needs_hecate is True

    row_no = {**row, "needs_hecate": "no — small scripts"}
    src_no = project_step.adapt("project:proj_1", row_no, why="take a step", now=T0)
    assert isinstance(src_no, IntentionSourceV1)
    assert src_no.needs_hecate is False


def test_project_choice_adapt_shows_real_hecate_budget():
    row = {
        "ideas": [],
        "projects": [],
        "endings": [],
        "last_shown_full": [],
        "hecate_sessions": [
            {
                "session_id": "hsess_000000000001",
                "project_id": "proj_1",
                "state": "ended",
                "asked_at": (T0 - timedelta(days=1)).isoformat(),
                "woke_at": (T0 - timedelta(days=1)).isoformat(),
                "ended_at": (T0 - timedelta(days=1) + timedelta(minutes=120)).isoformat(),
                "woken_by": "juniper",
                "steps_run": 3,
                "end_reason": "finished",
                "updated_at": (T0 - timedelta(days=1)).isoformat(),
            }
        ],
    }
    src = project_choice.adapt("project_choice:1", row, why="shelf has ideas", now=T0)
    assert isinstance(src, IntentionSourceV1)
    assert "2 of 3 sessions" in src.prompt
    assert "7.0 of 9.0 hours" in src.prompt
    assert "Do not start a session from this turn." in src.prompt


def test_hub_build_carry_request_routes_needs_hecate_to_agent_deep():
    hub_dir = str(REPO_ROOT / "services" / "orion-hub")
    if hub_dir not in sys.path:
        sys.path.insert(0, hub_dir)
    from scripts.intention_order import build_carry_request

    order = IntentionOrderV1(
        concern_id="0123456789abcdef",
        event_ref="project:proj_1",
        run_id="intention-0123456789abcdef",
        correlation_id="corr-1",
        prime_act_id="act-1",
        why="step on hecate",
    )
    src = IntentionSourceV1(
        source="project_step",
        horizon_at=T0 + timedelta(days=7),
        prompt="work on proj_1",
        route="notes_only",
        workdir="/mnt/orion-fcc/projects/proj_1",
        needs_hecate=True,
    )
    req = build_carry_request(order, src)
    assert req.admission.preferred_lane == "agent-deep"
    assert req.admission.resource == "llm.route.agent-deep"

    src_normal = src.model_copy(update={"needs_hecate": False})
    req_normal = build_carry_request(order, src_normal)
    assert req_normal.admission.preferred_lane == "agent"
    assert req_normal.admission.resource == "llm.route.agent"


def test_dig_project_sessions_command():
    class FakeRunner:
        def __init__(self, rows: list[dict]) -> None:
            self._rows = rows

        def run(self, sql: str, flags: list[str]) -> tuple[str, int]:
            return "\n".join(json.dumps(r) for r in self._rows), 0

    lines, data = dig_project.cmd_sessions(FakeRunner([]))
    assert lines == ["no hecate sessions yet"]
    assert data == {"rows": []}

    row = {
        "session_id": "hsess_abc123456789",
        "project_id": "proj_1",
        "state": "ended",
        "woken_by": "juniper",
        "steps_run": 4,
        "end_reason": "no_next_step",
        "peak_cabinet_temp_c": 31.4,
        "closet_temp_peak_c": 33.2,
    }
    lines, data = dig_project.cmd_sessions(FakeRunner([row]))
    assert lines[0] == "1 hecate session(s)"
    assert "hsess_abc123456789" in lines[1]
    assert "peak_cab=31.4C" in lines[1]
    assert "peak_closet=33.2C" in lines[1]
