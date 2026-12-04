"""Hub host-reach panel (safe-sandbox D3): drift / stale / failed are red."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HUB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HUB), str(REPO)]

from scripts.host_reach_census_routes import build_panel  # noqa: E402


def test_privileged_drift_turns_panel_red() -> None:
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)
    rows = [
        {
            "run_id": "run-1",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "",
            "service": "",
            "compose_key": "",
            "reason": "",
            "registry_status": "",
            "drift": False,
            "error": "",
        },
        {
            "run_id": "run-1",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "hand-started",
            "service": "",
            "compose_key": "",
            "reason": "privileged",
            "registry_status": "missing",
            "drift": True,
            "error": "",
        },
    ]
    panel = build_panel(rows, now=now)
    assert panel["panel"] == "red"
    assert panel["reason"] == "missing"
    assert panel["drift_count"] == 1
    assert panel["missing_count"] == 1
    assert panel["rows"][0]["reason"] == "privileged"


def test_db_error_and_no_rows_are_red() -> None:
    panel = build_panel([], db_error="UndefinedTable: orion_host_reach_census")
    assert panel["panel"] == "red"
    assert panel["reason"] == "db_unavailable"
    assert panel["stale"] is True
    empty = build_panel([])
    assert empty["panel"] == "red"
    assert empty["reason"] == "no_census"


def test_unreviewed_backlog_is_red_with_split_counts() -> None:
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)
    rows = [
        {
            "run_id": "run-u",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "",
            "drift": False,
            "error": "",
            "reason": "",
            "registry_status": "",
        },
        {
            "run_id": "run-u",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "known-organ",
            "service": "organ",
            "compose_key": "services/orion-x/docker-compose.yml:organ",
            "reason": "privileged",
            "registry_status": "unreviewed",
            "drift": True,
            "error": "",
        },
        {
            "run_id": "run-u",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "door",
            "service": "docker-door",
            "compose_key": "services/orion-docker-door/docker-compose.yml:docker-door",
            "reason": "socket:/var/run/docker.sock",
            "registry_status": "decided",
            "drift": False,
            "error": "",
        },
    ]
    panel = build_panel(rows, now=now)
    assert panel["panel"] == "red"
    assert panel["reason"] == "unreviewed"
    assert panel["unreviewed_count"] == 1
    assert panel["decided_count"] == 1
    assert panel["missing_count"] == 0
    # missing/unreviewed sort before decided
    assert panel["rows"][0]["registry_status"] == "unreviewed"


def test_stale_good_run_is_red() -> None:
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)
    old = now - timedelta(hours=3)
    rows = [{
        "run_id": "run-old",
        "run_at": old.isoformat(),
        "status": "ok",
        "container": "door",
        "service": "docker-door",
        "compose_key": "services/orion-docker-door/docker-compose.yml:docker-door",
        "reason": "socket:/var/run/docker.sock",
        "registry_status": "decided",
        "drift": False,
        "error": "",
    }]
    panel = build_panel(rows, now=now)
    assert panel["panel"] == "red"
    assert panel["stale"] is True
    assert panel["reason"] == "stale"


def test_census_failed_is_red_not_calm() -> None:
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)
    rows = [{
        "run_id": "run-fail",
        "run_at": now.isoformat(),
        "status": "census_failed",
        "container": "",
        "reason": "",
        "registry_status": "",
        "drift": False,
        "error": "daemon down",
    }]
    panel = build_panel(rows, now=now)
    assert panel["panel"] == "red"
    assert panel["reason"] == "census_failed"
    assert panel["error"] == "daemon down"


def test_decided_fresh_run_is_ok() -> None:
    now = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)
    rows = [
        {
            "run_id": "run-ok",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "",
            "drift": False,
            "error": "",
            "reason": "",
            "registry_status": "",
        },
        {
            "run_id": "run-ok",
            "run_at": now.isoformat(),
            "status": "ok",
            "container": "orion-athena-docker-door",
            "service": "docker-door",
            "compose_key": "services/orion-docker-door/docker-compose.yml:docker-door",
            "reason": "socket:/var/run/docker.sock",
            "registry_status": "decided",
            "drift": False,
            "error": "",
        },
    ]
    panel = build_panel(rows, now=now)
    assert panel["panel"] == "ok"
    assert panel["stale"] is False
    assert panel["drift_count"] == 0


def test_routes_wired_in_main() -> None:
    main = (HUB / "scripts/main.py").read_text(encoding="utf-8")
    assert "host_reach_router" in main
    assert "host_reach_page_router" in main
    index = (HUB / "templates/index.html").read_text(encoding="utf-8")
    assert 'data-panel="host-reach"' in index
    assert 'id="host-reach"' in index
