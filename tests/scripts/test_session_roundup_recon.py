"""scripts/session_roundup_recon.py: the nothing-is-lost recon exits 1 on an alert, 0 when clean; seats prints a row
per day. psql is faked: the SQL runs live only (read-only)."""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("session_roundup_recon", ROOT / "scripts" / "session_roundup_recon.py")
recon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recon)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_live_hub(monkeypatch):
    # Never read the live Hub container's env from a test.
    monkeypatch.setattr(recon, "_container_value", lambda key: None)


def _fake(threads, turns, seats=None):
    def psql_json(_psql, sql):
        if "FROM orion_session_thread WHERE" in sql:
            return threads
        if "FROM orion_session_turn" in sql:
            return turns
        return seats or []
    return psql_json


def test_recon_exits_1_on_an_overdue_message_and_0_when_answered(monkeypatch, capsys):
    # Half an hour past the bound of the shipped deadline; pinned, so a local .env cannot change the result.
    deadline = recon.HUB_SETTINGS_DEFAULT_SEC
    monkeypatch.setattr(recon, "hub_run_deadline", lambda: (deadline, "Hub settings default"))
    overdue_after = recon.core.recon_bounds(deadline)[0]
    old = (datetime.now(timezone.utc) - timedelta(seconds=overdue_after + 1800)).isoformat()
    threads = [{"thread_id": "t1", "status": "held", "status_reason": None, "pr_number": 4106,
                "last_roundup_id": None, "updated_at": old}]
    turns = [{"thread_id": "t1", "seq": 1, "speaker": "session", "created_at": old, "meta": None}]
    monkeypatch.setattr(recon, "psql_json", _fake(threads, turns))
    assert recon.main(["recon"]) == 1 and "OVERDUE" in capsys.readouterr().out
    turns.append({"thread_id": "t1", "seq": 2, "speaker": "orion", "created_at": old, "meta": {}})
    assert recon.main(["recon"]) == 0 and "OK: nothing lost" in capsys.readouterr().out


def test_seats_prints_one_row_per_day(monkeypatch, capsys):
    rows = [{"day": "2026-12-01", "other_agent_runs": 107, "wait_p50_min": 5.3, "wait_p90_min": 21.0,
             "wait_max_min": 36.0, "roundup_seat_hours": 8.0, "roundup_leases": 30}]
    monkeypatch.setattr(recon, "psql_json", _fake([], [], rows))
    assert recon.main(["seats"]) == 0
    out = capsys.readouterr().out
    assert "2026-12-01" in out and "8.0" in out


# --- Orion's second review of #4141 (Q2 bounds, Q7 consult wait) ---------------------------------------------


def test_hub_settings_default_is_pinned():
    import re
    text = (ROOT / "services" / "orion-hub" / "app" / "settings.py").read_text(encoding="utf-8")
    m = re.search(r"HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC: float = Field\(default=([0-9.]+)\)", text)
    assert m and float(m.group(1)) == recon.HUB_SETTINGS_DEFAULT_SEC


def test_run_deadline_source_order():
    assert recon.hub_run_deadline({"HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC": "7200"}, container=lambda k: "999") == (
        7200.0, "env HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC")
    assert recon.hub_run_deadline({}, container=lambda k: "18000") == (18000.0, "container orion-athena-hub")
    deadline, source = recon.hub_run_deadline({}, container=lambda k: None)
    assert source.startswith("services/orion-hub/") or source == "Hub settings default"


def test_the_live_hub_container_is_never_read_from_a_test():
    # The default reader was bound at import, so the fixture above did nothing and tests read the live Hub.
    _, source = recon.hub_run_deadline({})
    assert "container" not in source


def test_recon_uses_hubs_bounds_and_prints_them(monkeypatch, capsys):
    # A message 6.2 h old: overdue at the 6 h floor (deadline 3 h), not with the 18000 s deadline given below (6.5 h bound).
    old = (datetime.now(timezone.utc) - timedelta(hours=6.2)).isoformat()
    threads = [{"thread_id": "t1", "status": "held", "status_reason": None, "pr_number": 1,
                "last_roundup_id": None, "updated_at": old}]
    turns = [{"thread_id": "t1", "seq": 1, "speaker": "session", "created_at": old, "meta": None}]
    monkeypatch.setattr(recon, "psql_json", _fake(threads, turns))
    monkeypatch.setattr(recon, "hub_run_deadline", lambda: (18000.0, "container orion-athena-hub"))
    assert recon.main(["recon"]) == 0
    out = capsys.readouterr().out
    assert "bounds: overdue after 6.50 h, stuck after 5.50 h (run deadline 18000 s from container" in out
    assert recon.main(["recon", "--run-deadline-sec", "10800"]) == 1
    assert "overdue after 6.00 h" in capsys.readouterr().out


def test_seats_prints_consult_wait(monkeypatch, capsys):
    rows = [{"day": "2026-12-01", "other_agent_runs": 165, "wait_p50_min": 5.3, "wait_p90_min": 19.8,
             "wait_max_min": 36.4, "consult_runs": 7, "consult_p50_min": 0.4, "consult_p90_min": 8.1,
             "roundup_seat_hours": 12.2, "roundup_leases": 48}]
    seen = {}

    def psql_json(_psql, sql):
        seen["sql"] = sql
        return rows
    monkeypatch.setattr(recon, "psql_json", psql_json)
    assert recon.main(["seats"]) == 0
    out = capsys.readouterr().out
    assert "c p50" in out and "8.1" in out and "consult.orion_turn" in out
    assert "w.workflow = 'consult.orion_turn'" in seen["sql"]


def test_env_file_value_handles_export_and_comments(tmp_path):
    env = tmp_path / ".env"
    env.write_text("export HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC=18000  # five hours\nOTHER=1\n")
    assert recon._env_file_value(env, "HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC") == "18000"
    assert recon._env_file_value(tmp_path / "missing", "X") is None


def test_rounds_lists_the_per_round_record_and_counts_head_not_recorded(monkeypatch, capsys):
    # Orion, #4254 r1 Q7: a reader for the per-round record that needs no new grant (the same psql path as recon).
    rows = [{"created_at": "2026-12-02T21:00:00+00:00", "roundup_id": "session-roundup-20261202T2045",
             "thread_id": "t1", "pr_number": 4254, "head_sha": "abcdef123456", "head_recorded": True,
             "turn_correlation_id": "6c1b70ee", "run_correlation_id": "cf74887f"},
            {"created_at": "2026-12-02T22:00:00+00:00", "roundup_id": "session-roundup-20261202T2100",
             "thread_id": "t2", "pr_number": 7, "head_sha": None, "head_recorded": False,
             "turn_correlation_id": None, "run_correlation_id": "c04352f1"}]
    seen = []

    def psql_json(_psql, sql):
        seen.append(sql)
        return rows
    monkeypatch.setattr(recon, "psql_json", psql_json)
    assert recon.main(["rounds", "--days", "3"]) == 0
    out = capsys.readouterr().out
    assert "abcdef123456" in out and "6c1b70ee" in out
    assert "rounds: 2  with head_recorded false: 1 (session-roundup-20261202T2100)" in out
    assert "speaker = 'orion'" in seen[0] and "days => 3" in seen[0]
