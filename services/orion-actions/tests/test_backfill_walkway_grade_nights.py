"""scripts/backfill_walkway_grade_nights.py: a late entry says so, counts only up to its night, never doubles one."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import backfill_walkway_grade_nights as bf  # noqa: E402

NIGHT = date(2026, 12, 21)
NOW = datetime(2026, 12, 30, 18, 5, tzinfo=timezone.utc)
ROW = {"expectation_id": "e1", "subject_key": "individual:x", "subject_label": "vehicle #1b9205", "peak_minute": 353,
       "status": "met", "window_start": "2026-12-21T12:40:00+00:00", "window_end": "2026-12-21T13:05:00+00:00"}


def test_the_entry_says_it_is_late_and_keeps_its_night() -> None:
    trigger = bf.build_trigger(NIGHT, [ROW], [], counted_at=NOW)
    seed = json.loads(trigger.prompt_seed)
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-21" and "written late on 2026-12-30" in trigger.summary
    assert "written late, on 2026-12-30" in seed["lines"][0]   # also in the plain fallback
    assert seed["lines"][1:] == ["In all, as counted on 2026-12-30 at 11:05: 1 confirmed.", "confirmed: vehicle #1b9205 (around 05:53)"]
    assert bf.wf.grade_seed_note(trigger).endswith(" written_late")   # on the act, beside the failed ones
    with pytest.raises(SystemExit):
        bf.build_trigger(NIGHT, [], [], counted_at=NOW)


def test_the_stored_text_opens_with_late_and_ends_with_dated_totals_whatever_the_model_wrote() -> None:
    from orion.journaler.schemas import JournalEntryDraftV1

    trigger = bf.build_trigger(NIGHT, [ROW], [], counted_at=NOW)
    seed = json.loads(trigger.prompt_seed)
    for body in ("A quiet page that forgets both.", "90 confirmed."):   # kept, and replaced by the plain lines
        draft, _ = bf.wf.guard_walkway_draft(JournalEntryDraftV1(mode="digest", title="A quiet street", body=body), trigger)
        assert draft.title == "Walkway grade · 2026-12-21 (written late)"
        assert draft.body.startswith("This entry is written late, on 2026-12-30.")
        assert draft.body.count(seed["lines"][0]) == 1
        assert draft.body.count("In all, as counted on 2026-12-30 at 11:05: 1 confirmed.") == 1
        assert bf.wf.guard_walkway_draft(draft, trigger) == (draft, [])   # its own lines pass the check


def test_a_correction_stands_beside_the_entry_and_says_what_was_wrong() -> None:
    from orion.journaler.schemas import JournalEntryDraftV1

    night = date(2026, 12, 29)
    then = {"confirmed": 47, "disconfirmed": 42, "unscored": 1, "not scored yet": 9}
    trigger = bf.build_trigger(night, [ROW], [], counted_at=NOW, corrects=("2026-12-30T05:31:33+00:00", then))
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-29:correction"
    assert bf.wf.grade_seed_note(trigger).endswith(" correction written_late")
    first = json.loads(trigger.prompt_seed)["lines"][0]
    assert first == ("This corrects the entry for 2026-12-29, written on 2026-12-29 at 22:31. It said '90 confirmed rows', "
                     "but 90 was every verdict together. When it was written: 47 confirmed, 42 disconfirmed, 1 unscored, "
                     "9 not scored yet.")

    def check(body: str):
        return bf.wf.guard_walkway_draft(JournalEntryDraftV1(mode="digest", title=None, body=body), trigger)

    for true in ("The first entry said 90 confirmed, but 90 was every verdict together.", "My first entry called all 90 confirmed.",
                 "When it was written 47 were confirmed. Now it is 1 confirmed."):
        draft, bad = check(true)
        assert bad == [] and draft.body.startswith(first) and true in draft.body, true
        assert draft.title == "Walkway grade correction · 2026-12-29"
    for wrong in ("All 90 were confirmed.", "Now 47 were confirmed.", "The entry was wrong. In truth 90 were confirmed."):
        draft, bad = check(wrong)
        assert bad and draft.body.split("\n\n") == [first, "In all, as counted on 2026-12-30 at 11:05: 1 confirmed."], wrong


def test_only_a_known_wrong_entry_can_be_corrected_and_only_once(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--correct"])
    with pytest.raises(SystemExit):
        bf.main()
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-29", "--correct"])
    monkeypatch.setattr(bf, "read", lambda q: [])
    assert bf.main() == 0 and "no entry to correct" in capsys.readouterr().out
    entry = {"entry_id": "a", "created_at": "2026-12-30T05:31:33+00:00", "body": "It arrived with 90 confirmed rows."}
    monkeypatch.setattr(bf, "read", lambda q: [entry])
    assert bf.main() == 0 and "already written" in capsys.readouterr().out
    entry["body"] = "47 confirmed."   # the quote must stand in the stored text
    assert bf.main() == 0 and "does not say '90 confirmed rows'" in capsys.readouterr().out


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
