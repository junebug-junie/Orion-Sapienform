"""scripts/backfill_walkway_grade_nights.py: a late entry says so, counts only up to its night, never doubles one."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import backfill_walkway_grade_nights as bf  # noqa: E402

NIGHT = date(2026, 12, 21)
ROW = {"expectation_id": "e1", "subject_key": "individual:x", "subject_label": "vehicle #1b9205", "peak_minute": 353,
       "status": "met", "window_start": "2026-12-21T12:40:00+00:00", "window_end": "2026-12-21T13:05:00+00:00"}


def test_the_entry_says_it_is_late_and_keeps_its_night() -> None:
    trigger = bf.build_trigger(NIGHT, [ROW], [], written_on=date(2026, 12, 30))
    seed = json.loads(trigger.prompt_seed)
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-21" and "written late on 2026-12-30" in trigger.summary
    assert "written late, on 2026-12-30" in seed["lines"][0]   # also in the plain fallback
    assert seed["lines"][1:] == ["In all: 1 confirmed.", "confirmed: vehicle #1b9205 (around 05:53)"]
    assert bf.wf.grade_seed_note(trigger).endswith(" written_late")   # on the act, beside the failed ones
    with pytest.raises(SystemExit):
        bf.build_trigger(NIGHT, [], [], written_on=date(2026, 12, 30))


def test_the_queries_stop_at_the_night() -> None:
    assert "< '2026-12-22T00:00:00-07:00'" in bf.rows_sql(NIGHT)
    assert ">= '2026-12-08T00:00:00-07:00'" in bf.calibration_sql(NIGHT)
    assert "< '2026-12-22T00:00:00-07:00'" in bf.calibration_sql(NIGHT)


def test_a_written_night_and_a_dry_run_send_nothing(monkeypatch, capsys) -> None:
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")
    monkeypatch.setattr(bf, "read", lambda q: [{"entry_id": "a", "created_at": "2026-12-22"}] if "journal_entries" in q else [])
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write"])
    assert bf.main() == 0 and "already written" in capsys.readouterr().out
    monkeypatch.setattr(bf, "read", lambda q: [ROW] if "expectation_id" in q else [])
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21"])
    assert bf.main() == 0 and "nothing was sent" in capsys.readouterr().out
