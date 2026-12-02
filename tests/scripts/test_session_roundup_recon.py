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


def _fake(threads, turns, seats=None):
    def psql_json(_psql, sql):
        if "FROM orion_session_thread WHERE" in sql:
            return threads
        if "FROM orion_session_turn" in sql:
            return turns
        return seats or []
    return psql_json


def test_recon_exits_1_on_an_overdue_message_and_0_when_answered(monkeypatch, capsys):
    old = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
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
