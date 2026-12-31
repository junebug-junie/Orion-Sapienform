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


def _import_hub_intention_order():
    """Import ``services/orion-hub/scripts/intention_order.py`` even if top-level ``scripts`` was loaded."""
    hub_dir = str(REPO_ROOT / "services" / "orion-hub")
    hub_scripts = str(REPO_ROOT / "services" / "orion-hub" / "scripts")
    if hub_dir not in sys.path:
        sys.path.insert(0, hub_dir)
    pkg = sys.modules.get("scripts")
    if pkg is not None and hasattr(pkg, "__path__") and hub_scripts not in pkg.__path__:
        pkg.__path__.insert(0, hub_scripts)
    from scripts import intention_order  # type: ignore[import-not-found]
    return intention_order


def test_hub_build_carry_request_routes_needs_hecate_to_agent_deep():
    build_carry_request = _import_hub_intention_order().build_carry_request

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


def test_notify_request_triggers_email_delivery_for_hecate_project_session():
    notify_dir = str(REPO_ROOT / "services" / "orion-notify")
    if notify_dir not in sys.path:
        sys.path.insert(0, notify_dir)
    from app.email_delivery import should_send_email  # type: ignore[import-not-found]
    from orion.schemas.notify import NotificationRequest

    main_src = (REPO_ROOT / "services/orion-durable-runs/app/main.py").read_text(encoding="utf-8")
    assert 'event_kind="hecate_project_session"' in main_src
    assert "channels_requested=notify_channels_for(" in main_src
    assert "api_token=token" in main_src
    assert "dedupe_key=" in main_src

    req = NotificationRequest(
        source_service="orion-durable-runs",
        event_kind="hecate_project_session",
        severity="warning",
        title="Hecate session requested",
        body_text="Project proj_1 opened a hecate session.",
        channels_requested=["in_app", "email"],
    )
    ok, reason = should_send_email(req)
    assert ok is True
    assert reason == "channels_requested=email"

    req_quiet = req.model_copy(update={"channels_requested": ["in_app"]})
    ok_q, _ = should_send_email(req_quiet)
    assert ok_q is False


@pytest.mark.asyncio
async def test_hub_intention_desk_hecate_http_urlopen_and_wait_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    IntentionDesk = _import_hub_intention_order().IntentionDesk

    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    workdir = tmp_path / "proj_1"
    workdir.mkdir()

    state = {"response": {}, "start_calls": [], "attach_calls": []}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/project-sessions/start":
                state["start_calls"].append(body)
                payload = json.dumps(state["response"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            elif self.path.endswith("/attach-run"):
                state["attach_calls"].append((self.path, body))
                payload = json.dumps({"session_id": "hsess_live000001", "active_run_id": body.get("run_id")}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    class _Conn:
        async def fetchrow(self, sql: str, *args):
            if "FROM orion_project p" in sql:
                return {
                    "project_id": "proj_1",
                    "title": "Heavy project",
                    "why": "needs big model",
                    "status": "active",
                    "workdir": str(workdir),
                    "opened_at": T0 - timedelta(days=1),
                    "closed_at": None,
                    "last_step_corr": None,
                    "needs_hecate": "yes — needs 70B",
                }
            return None

        async def fetch(self, sql: str, *args):
            return []

        async def fetchval(self, sql: str, *args):
            return 0

    class _Acquire:
        async def __aenter__(self):
            return _Conn()

        async def __aexit__(self, *a):
            return False

    class _Pool:
        def acquire(self):
            return _Acquire()

    class _Durable:
        def __init__(self) -> None:
            self.submitted: list[dict] = []

        async def get_run(self, run_id: str):
            return None

        async def submit(self, payload: dict):
            self.submitted.append(payload)
            return 202, "accepted"

    try:
        durable = _Durable()
        desk = IntentionDesk(
            pool_provider=lambda: _Pool(),
            durable=durable,
            outreach_provider=lambda: None,
            clock=lambda: T0,
            head_reader=lambda _: None,
            durable_runs_url=f"http://127.0.0.1:{port}",
            now_reader=lambda *a, **kw: {"lived": [], "unread": False},
            session_starter=None,  # production urlopen path
        )
        order = IntentionOrderV1(
            concern_id="0123456789abcdef",
            event_ref="project:proj_1",
            run_id="intention-0123456789abcdef",
            correlation_id="corr-1",
            prime_act_id="act-1",
            why="step on hecate",
            timeout_sec=3600.0,
        )

        # 1. Session opened in state="asked" -> wait gate returns unavailable, no run submitted.
        state["response"] = {
            "ok": True,
            "status": "opened",
            "session_id": "hsess_live000001",
            "state": "asked",
            "step_cutoff_at": None,
        }
        r_wait = await desk.order(order)
        assert r_wait.status == "unavailable"
        assert "asked" in (r_wait.detail or "")
        assert durable.submitted == []
        assert len(state["start_calls"]) == 1

        # 2. Session running with 15-minute cutoff -> horizon/timeout clamped, submitted, and attached.
        cutoff = T0 + timedelta(minutes=15)
        state["response"] = {
            "ok": True,
            "status": "reused",
            "session_id": "hsess_live000001",
            "state": "running",
            "step_cutoff_at": cutoff.isoformat(),
        }
        r_run = await desk.order(order)
        assert r_run.status == "submitted"
        assert r_run.horizon_at == cutoff
        assert len(durable.submitted) == 1
        assert durable.submitted[0]["admission"]["preferred_lane"] == "agent-deep"
        assert durable.submitted[0]["brief"]["timeout_sec"] == pytest.approx(900.0)
        assert state["attach_calls"] == [
            ("/project-sessions/hsess_live000001/attach-run", {"run_id": order.run_id})
        ]

        # 3. Past 150-minute cutoff (< MIN_HECATE_STEP_ROOM_SEC) -> refused without submitting.
        state["response"] = {
            "ok": True,
            "status": "reused",
            "session_id": "hsess_live000001",
            "state": "running",
            "step_cutoff_at": (T0 + timedelta(seconds=30)).isoformat(),
        }
        r_past = await desk.order(order)
        assert r_past.status == "refused"
        assert "150-minute" in (r_past.detail or "")
        assert len(durable.submitted) == 1

        # 4. Thermal or budget refusal -> refused without submitting.
        state["response"] = {
            "ok": False,
            "status": "refused",
            "detail": "hecate session refused: 3/3 sessions already used",
        }
        r_ref = await desk.order(order)
        assert r_ref.status == "refused"
        assert "3/3" in (r_ref.detail or "")
        assert len(durable.submitted) == 1

        # 5. Rolling-deploy HTTP 404 on /project-sessions/start -> retryable unavailable, not permanent refusal.
        desk_404 = IntentionDesk(
            pool_provider=lambda: _Pool(),
            durable=durable,
            outreach_provider=lambda: None,
            clock=lambda: T0,
            head_reader=lambda _: None,
            durable_runs_url=f"http://127.0.0.1:{port}/missing-prefix",
            now_reader=lambda *a, **kw: {"lived": [], "unread": False},
            session_starter=None,
        )
        r_404 = await desk_404.order(order)
        assert r_404.status == "unavailable"
        assert "http_404" in (r_404.detail or "")
    finally:
        server.shutdown()
        server.server_close()
