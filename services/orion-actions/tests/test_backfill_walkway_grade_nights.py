"""scripts/backfill_walkway_grade_nights.py: a late entry says so, counts only up to its night, reads over TCP,
and --write refuses to clear the next night until its own act reads back marked."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import backfill_walkway_grade_nights as bf  # noqa: E402

NIGHT = date(2026, 12, 21)
COUNTED = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)
ROW = {"expectation_id": "e1", "subject_key": "individual:x", "subject_label": "vehicle #1b9205", "peak_minute": 353,
       "status": "met", "window_start": "2026-12-21T12:40:00+00:00", "window_end": "2026-12-21T13:05:00+00:00"}
ACT_NOTE_MARKED = "entry_id=e-1 mode=digest seed=whole rows=1/1 bands=0 written_late"
ACT_NOTE_BARE = "entry_id=e-1 mode=digest seed=whole rows=1/1"


def _act_row(note: str) -> dict:
    return {"act_id": "act_x", "outcome_value": 1, "outcome_note": note,
            "opened_at": "2026-12-30 13:00:00+00", "closed_at": "2026-12-30 13:00:31+00"}


def test_the_entry_says_it_is_late_and_keeps_its_night() -> None:
    trigger = bf.build_trigger(NIGHT, [ROW], [], counted_at=COUNTED)
    seed = json.loads(trigger.prompt_seed)
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-21" and "written late on 2026-12-30" in trigger.summary
    assert "written late, on 2026-12-30" in seed["lines"][0]   # also in the plain fallback
    assert seed["lines"][1].startswith("Rules in force that night")  # the absence of parts-of-day is said, not implied
    assert seed["lines"][2] == "confirmed: vehicle #1b9205 (around 05:53)"
    assert seed["written_late"] is True
    with pytest.raises(SystemExit):
        bf.build_trigger(NIGHT, [], [], counted_at=COUNTED)


def test_the_queries_stop_at_the_night() -> None:
    assert "< '2026-12-22T00:00:00-07:00'" in bf.rows_sql(NIGHT)
    assert ">= '2026-12-08T00:00:00-07:00'" in bf.calibration_sql(NIGHT)
    assert "< '2026-12-22T00:00:00-07:00'" in bf.calibration_sql(NIGHT)


def test_reads_go_over_tcp_not_docker_and_refuse_writes(monkeypatch) -> None:
    seen = []

    def fake_run(argv, **_kw):
        seen.append(argv)
        return SimpleNamespace(stdout="[]")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv(bf.DSN_ENV, "postgresql://orion_readonly@db:5432/conjourney")
    assert bf.read("SELECT 1 AS one") == []
    assert seen[0][0] == "psql" and bf.DSN_ENV and "postgresql://orion_readonly@db:5432/conjourney" in seen[0]
    assert "docker" not in seen[0] and "BEGIN READ ONLY" in seen[0]
    with pytest.raises(ValueError, match="one statement only"):
        bf.read("SELECT 1; UPDATE journal_entries SET title = 'x'")
    with pytest.raises(ValueError, match="outside the transaction"):
        bf.read("SELECT set_config('search_path', 'x', false)")
    monkeypatch.delenv(bf.DSN_ENV)
    with pytest.raises(SystemExit, match=bf.DSN_ENV):
        bf.read("SELECT 1")


def test_read_back_sql_refuses_anything_that_is_not_a_plain_id() -> None:
    assert "'walkway_grade:walkway:2026-12-29'" in bf._entry_sql("walkway_grade:walkway:2026-12-29")
    with pytest.raises(SystemExit, match="characters"):
        bf._entry_sql("walkway_grade:walkway:2026-12-29' ; --")
    with pytest.raises(SystemExit, match="characters"):
        bf._act_sql(entry_id="e-1' OR 1=1 --", since=None)


def test_a_failing_psql_never_prints_the_dsn(monkeypatch) -> None:
    def boom(argv, **_kw):
        raise subprocess.CalledProcessError(3, argv, stderr="FATAL: password authentication failed")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setenv(bf.DSN_ENV, "postgresql://orion_readonly:sekret@db:5432/conjourney")
    with pytest.raises(SystemExit) as got:
        bf.read("SELECT 1")
    assert "sekret" not in str(got.value) and "password authentication failed" in str(got.value)


def _stub_rows(monkeypatch, act_note: str | None) -> None:
    """read() stub: night unwritten at first, then entry + act; rows/calibration normal."""
    state = {"entry": None}

    def fake_read(q: str) -> list[dict]:
        if "journal_entries" in q:
            return [state["entry"]] if state["entry"] and ":correction" not in q else []
        if "grammar_acts" in q:
            return [_act_row(act_note)] if act_note else []
        if "expectation_id" in q:
            state["entry"] = {"entry_id": "e-1", "created_at": "2026-12-30 13:00:30+00"}
            return [ROW]
        return []
    monkeypatch.setattr(bf, "read", fake_read)


def test_a_write_landing_unmarked_refuses_to_clear_the_next_night(monkeypatch, capsys) -> None:
    async def fake_send(*_a):
        return "corr-1"
    monkeypatch.setattr(bf, "send", fake_send)
    monkeypatch.setattr(bf, "VERIFY_POLL_SEC", 0)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")
    _stub_rows(monkeypatch, ACT_NOTE_BARE)
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write", "--wait", "5"])
    assert bf.main() == 1
    out = capsys.readouterr().out
    assert "NOT MARKED" in out and "do not run the next night" in out


def test_a_write_with_the_marker_marks_the_night_safe(monkeypatch, capsys) -> None:
    async def fake_send(*_a):
        return "corr-1"
    monkeypatch.setattr(bf, "send", fake_send)
    monkeypatch.setattr(bf, "VERIFY_POLL_SEC", 0)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")
    _stub_rows(monkeypatch, ACT_NOTE_MARKED)
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write", "--wait", "5"])
    assert bf.main() == 0
    assert "marked written_late" in capsys.readouterr().out


def test_check_reports_a_written_night_without_sending(monkeypatch, capsys) -> None:
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)
    monkeypatch.setattr(bf, "read", lambda q: (
        [{"entry_id": "e-old", "created_at": "2026-12-30 05:31:33+00"}] if "journal_entries" in q
        else [_act_row(ACT_NOTE_BARE)] if "grammar_acts" in q else []))
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-29", "--check"])
    assert bf.main() == 1
    assert "NOT MARKED" in capsys.readouterr().out


def test_a_correction_lands_beside_the_entry_it_corrects() -> None:
    trigger = bf.build_trigger(bf.LAST_NIGHT, [ROW], [], counted_at=datetime(2026, 12, 31, 14, 0, tzinfo=timezone.utc),
                               corrects=("2026-12-30 05:31:33.2+00", {"confirmed": 81, "disconfirmed": 0, "unscored": 9}))
    seed = json.loads(trigger.prompt_seed)
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-29:correction"
    assert seed["correction"] is True and seed["written_late"] is True
    assert "81 confirmed" in seed["lines"][0] and "Correction of the walkway grade" in trigger.summary


def test_a_dry_run_sends_nothing(monkeypatch, capsys) -> None:
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)
    monkeypatch.setattr(bf, "read", lambda q: [ROW] if "expectation_id" in q else [])
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21"])
    assert bf.main() == 0 and "nothing was sent" in capsys.readouterr().out
