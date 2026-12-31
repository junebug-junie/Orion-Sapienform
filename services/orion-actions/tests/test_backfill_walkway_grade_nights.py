"""scripts/backfill_walkway_grade_nights.py: a late entry says so and is stamped manual, counts only up to its
night, reads over TCP, refuses to send at all until the deployed consumer can mark, and --write tracks its own
act by entry_id / correlation id -- never by "the newest walkway act since I sent". A night nothing stands for is
MISSING and exits 1 (a send the consumer skipped lands there, never at 0), and a seed over the cap gives up this
script's own rules line before it refuses the night."""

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
NOW = datetime(2026, 12, 30, 18, 5, tzinfo=timezone.utc)
COUNTED = datetime(2026, 12, 30, 13, 0, tzinfo=timezone.utc)
ROW = {"expectation_id": "e1", "subject_key": "individual:x", "subject_label": "vehicle #1b9205", "peak_minute": 353,
       "status": "met", "window_start": "2026-12-21T12:40:00+00:00", "window_end": "2026-12-21T13:05:00+00:00"}
ACT_NOTE_MARKED = "entry_id=e-1 mode=digest seed=whole rows=1/1 bands=0 written_late"
ACT_NOTE_BARE = "entry_id=e-1 mode=digest seed=whole rows=1/1"
STORED_AT = "2026-12-30 05:31:33.202745+00"  # the shape psql really prints for a stored created_at


def _act_row(note: str) -> dict:
    return {"act_id": "act_x", "outcome_value": 1, "outcome_note": note,
            "opened_at": "2026-12-30 13:00:00+00", "closed_at": "2026-12-30 13:00:31+00"}


def test_the_entry_says_it_is_late_and_keeps_its_night() -> None:
    trigger = bf.build_trigger(NIGHT, [ROW], [], counted_at=COUNTED)
    seed = json.loads(trigger.prompt_seed)
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-21" and "written late on 2026-12-30" in trigger.summary
    assert trigger.source_kind == "manual"  # nightly entries keep "scheduler"; the entry row keeps this value
    assert "written late, on 2026-12-30" in seed["lines"][0]   # also in the plain fallback
    assert seed["lines"][1].startswith("Rules in force that night")  # the absence of parts-of-day is said, not implied
    # My two lines go on the front; where the builder puts its own lines after that is the builder's business
    # (#6078's adds a tally line), so the night's row line is checked by membership, not by position.
    assert "confirmed: vehicle #1b9205 (around 05:53)" in seed["lines"]
    assert seed["written_late"] is True
    with pytest.raises(SystemExit):
        bf.build_trigger(NIGHT, [], [], counted_at=COUNTED)


def test_the_queries_stop_at_the_night() -> None:
    assert "< '2026-12-22T00:00:00-07:00'" in bf.rows_sql(NIGHT)
    assert ">= '2026-12-08T00:00:00-07:00'" in bf.calibration_sql(NIGHT)
    assert "< '2026-12-22T00:00:00-07:00'" in bf.calibration_sql(NIGHT)


def test_reads_go_over_tcp_when_a_dsn_is_set_and_refuse_writes(monkeypatch) -> None:
    seen = []

    def fake_run(argv, **_kw):
        seen.append(argv)
        return SimpleNamespace(stdout="[]")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv(bf.DSN_ENV, "postgresql://orion_readonly@db:5432/conjourney")
    assert bf.read("SELECT 1 AS one") == []
    assert seen[0][0] == "psql" and seen[0][1] == "postgresql://orion_readonly@db:5432/conjourney"
    assert bf.DSN_ENV == "ORION_CURIOSITY_PG_DSN"  # the read role's DSN: no write role is ever picked up
    assert "docker" not in seen[0] and "BEGIN READ ONLY" in seen[0]
    with pytest.raises(ValueError, match="one statement only"):
        bf.read("SELECT 1; UPDATE journal_entries SET title = 'x'")
    with pytest.raises(ValueError, match="outside the transaction"):
        bf.read("SELECT set_config('search_path', 'x', false)")
    monkeypatch.delenv(bf.DSN_ENV)   # no DSN: the repo's one read door, same role, still read only
    assert bf.read("SELECT 1 AS one") == []
    assert seen[-1][:2] == ["docker", "exec"] and "orion_readonly" in seen[-1] and "BEGIN READ ONLY" in seen[-1]


def test_read_back_sql_refuses_anything_that_is_not_a_plain_id() -> None:
    assert "'walkway_grade:walkway:2026-12-29'" in bf._entry_sql("walkway_grade:walkway:2026-12-29")
    assert "source_kind" in bf._entry_sql("walkway_grade:walkway:2026-12-29")  # nightly vs backfill, from the row
    with pytest.raises(SystemExit, match="characters"):
        bf._entry_sql("walkway_grade:walkway:2026-12-29' ; --")
    with pytest.raises(SystemExit, match="characters"):
        bf._act_sql(entry_id="e-1' OR 1=1 --")
    with pytest.raises(SystemExit, match="characters"):
        bf._act_sql(corr="c-1' OR 1=1 --")


def test_the_act_is_matched_exactly_never_by_a_time_window() -> None:
    assert "outcome_note LIKE 'entry_id=e-1%'" in bf._act_sql(entry_id="e-1")
    assert "correlation_id = 'c-9'" in bf._act_sql(corr="c-9")  # the id on the envelope send() published
    with pytest.raises(SystemExit, match="newest"):
        bf._act_sql()  # "every walkway act, newest first" is not a match: another night's act can top it


def test_a_stored_timestamp_is_kept_to_its_own_shape() -> None:
    # psql prints created_at with a space, which _safe refuses on purpose -- the timestamp read back for
    # --correct goes through a validator made for its shape instead, injection and all.
    assert f"scored_at <= '{STORED_AT}'" in bf.then_sql(NIGHT, STORED_AT)
    through_json = "2026-12-30T05:31:33.202745+00:00"  # what read() really returns: json_agg writes a T
    assert f"scored_at <= '{through_json}'" in bf.then_sql(NIGHT, through_json)
    with pytest.raises(SystemExit, match="shape"):
        bf.then_sql(NIGHT, "2026-12-30 05:31:33+00' OR 1=1 --")


def test_a_failing_psql_never_prints_the_dsn(monkeypatch) -> None:
    def boom(argv, **_kw):
        raise subprocess.CalledProcessError(3, argv, stderr="FATAL: password authentication failed")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setenv(bf.DSN_ENV, "postgresql://orion_readonly:sekret@db:5432/conjourney")
    with pytest.raises(SystemExit) as got:
        bf.read("SELECT 1")
    assert "sekret" not in str(got.value) and "password authentication failed" in str(got.value)


def _stub_rows(monkeypatch, act_note: str | None, *, probe_marked: bool = True) -> None:
    """read() stub: night unwritten at first, then entry + act; the written_late probe answers as asked."""
    state = {"entry": None}

    def fake_read(q: str) -> list[dict]:
        if "written_late" in q and "grammar_acts" in q:
            return [{"act_id": "act_old"}] if probe_marked else []
        if "journal_entries" in q:
            return [state["entry"]] if state["entry"] and ":correction" not in q else []
        if "grammar_acts" in q:
            return [_act_row(act_note)] if act_note else []
        if "expectation_id" in q:
            state["entry"] = {"entry_id": "e-1", "created_at": "2026-12-30 13:00:30+00", "source_kind": "manual"}
            return [ROW]
        return []
    monkeypatch.setattr(bf, "read", fake_read)


def test_a_write_refuses_to_send_until_the_consumer_can_mark(monkeypatch) -> None:
    """No marked act in the record AND no marker in the deployed consumer file -> nothing is published."""
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)
    _stub_rows(monkeypatch, ACT_NOTE_MARKED, probe_marked=False)

    def no_docker(argv, **_kw):
        raise FileNotFoundError("docker: door closed")
    monkeypatch.setattr(subprocess, "run", no_docker)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write", "--wait", "5"])
    with pytest.raises(SystemExit, match="written_late"):
        bf.main()


def test_a_write_sends_when_the_deployed_file_already_adds_the_marker(monkeypatch, capsys) -> None:
    sent = []

    async def fake_send(_trigger, _bus):
        sent.append("corr-1")
        return "corr-1"
    monkeypatch.setattr(bf, "send", fake_send)
    monkeypatch.setattr(bf, "VERIFY_POLL_SEC", 0)
    _stub_rows(monkeypatch, ACT_NOTE_MARKED, probe_marked=False)

    def fake_docker_cp(argv, **_kw):
        assert argv[:2] == ["docker", "cp"] and bf.PROBE_FILE in argv[2]
        Path(argv[-1]).write_text("def build_grade_seed(...): ... written_late ...")
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(subprocess, "run", fake_docker_cp)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write", "--wait", "5"])
    assert bf.main() == 0 and sent == ["corr-1"]
    out = capsys.readouterr().out
    assert "contains the written_late marker" in out and "marked written_late" in out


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


def test_check_clears_a_nightly_entry_without_demanding_the_marker(monkeypatch, capsys) -> None:
    """The night the scheduler did write must not read as a failure: its act carries no written_late by design,
    and demanding one would stop the operator off a night that needs nothing."""
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)

    def fake_read(q: str) -> list[dict]:
        if "journal_entries" in q:
            return ([] if ":correction" in q else
                    [{"entry_id": "e-old", "created_at": STORED_AT, "source_kind": "scheduler"}])
        if "grammar_acts" in q:
            return [_act_row(ACT_NOTE_BARE)]
        return []
    monkeypatch.setattr(bf, "read", fake_read)
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-29", "--check"])
    assert bf.main() == 0
    out = capsys.readouterr().out
    assert "source_kind=scheduler" in out and "needs no backfill" in out and "NOT MARKED" not in out


def test_check_still_fails_a_backfill_entry_that_landed_unmarked(monkeypatch, capsys) -> None:
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)

    def fake_read(q: str) -> list[dict]:
        if "journal_entries" in q:
            return ([] if ":correction" in q else
                    [{"entry_id": "e-1", "created_at": "2026-12-30 13:00:30+00", "source_kind": "manual"}])
        if "grammar_acts" in q:
            return [_act_row(ACT_NOTE_BARE)]
        return []
    monkeypatch.setattr(bf, "read", fake_read)
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--check"])
    assert bf.main() == 1
    assert "NOT MARKED" in capsys.readouterr().out


def test_check_reports_missing_when_nothing_stands_for_the_night(monkeypatch, capsys) -> None:
    """No entry AND no act is the state a skipped send leaves, and it must not read as cleared: exit 0 here is
    exactly what the runbook ("do not run the next night until --check clears this one") would walk straight past."""
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)
    monkeypatch.setattr(bf, "read", lambda q: [])
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--check"])
    assert bf.main() == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and "no journal_entries row" in out and "NOT MARKED" not in out
    assert "self_monitor gate refused" in out and "TRACK_RECORD_FAILING_REASON" in out
    assert "journal cooldown" in out and "21,600" in out


def test_a_write_whose_send_was_skipped_exits_missing_not_cleared(monkeypatch, capsys) -> None:
    """The pre-check passed and the send published, but the consumer took a skip path: verify must name the
    causes instead of reporting a slow close, and must not exit as though the night were cleared."""
    async def fake_send(*_a):
        return "corr-1"
    monkeypatch.setattr(bf, "send", fake_send)
    monkeypatch.setattr(bf, "VERIFY_POLL_SEC", 0)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")

    def nothing_lands(q: str) -> list[dict]:
        if "written_late" in q and "grammar_acts" in q:
            return [{"act_id": "act_old"}]  # the pre-send probe: some marked act already stands
        if "expectation_id" in q:
            return [ROW]
        return []
    monkeypatch.setattr(bf, "read", nothing_lands)
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write", "--wait", "0"])
    assert bf.main() == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and "journal cooldown" in out and "self_monitor gate refused" in out
    assert "still not closed" not in out  # nothing was ever opened: a timeout is not the honest word here


def test_an_entry_with_no_act_yet_is_not_reported_as_a_skip(monkeypatch, capsys) -> None:
    """The compose ran, so the skip paths did NOT fire -- naming them here would send the operator to the wrong
    door. An entry without its act keeps its own word."""
    state = {"sent": False}

    async def fake_send(*_a):
        state["sent"] = True
        return "corr-1"
    monkeypatch.setattr(bf, "send", fake_send)
    monkeypatch.setattr(bf, "VERIFY_POLL_SEC", 0)
    monkeypatch.setenv("ORION_BUS_URL", "redis://unused")
    entry = {"entry_id": "e-1", "created_at": "2026-12-30 13:00:30+00", "source_kind": "manual"}

    def entry_only(q: str) -> list[dict]:
        if "written_late" in q and "grammar_acts" in q:
            return [{"act_id": "act_old"}]
        if "journal_entries" in q:
            return [entry] if state["sent"] and ":correction" not in q else []
        if "expectation_id" in q:
            return [ROW]
        return []
    monkeypatch.setattr(bf, "read", entry_only)
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21", "--write", "--wait", "0"])
    assert bf.main() == 1
    out = capsys.readouterr().out
    assert "but its act is not" in out and "MISSING" not in out and "journal cooldown" not in out


def test_the_rules_line_gives_before_the_seed_cap_does() -> None:
    """The builder returns its seed already inside GRADE_SEED_MAX_CHARS and this script prepends two lines onto
    that, so the heaviest night can cross with nothing left but its own caveat to trim."""
    seed = {"lines": ["This entry is written late, on 2026-12-30.", "Rules in force that night: every sighting "
                      "counted, cars I had no name for included.", "confirmed: vehicle #1b9205 (around 05:53)"],
            "written_late": True, "graded": [{"verdict": "confirmed"}] * 4}
    cap = bf._seed_chars(seed) - 1
    assert bf._fit_to_cap(seed, NIGHT, cap) is True
    assert not any(line.startswith("Rules in force") for line in seed["lines"])
    assert seed["lines"][0].startswith("This entry is written late") and seed["written_late"] is True
    assert bf._fit_to_cap(seed, NIGHT, cap=bf._seed_chars(seed)) is False  # already fitting: nothing more is cut


def test_a_night_too_heavy_for_even_the_late_note_is_refused_by_name() -> None:
    """No silent truncation and no silent night: if even the seed minus this script's rules line cannot fit,
    the refusal carries both numbers."""
    seed = {"lines": ["This entry is written late, on 2026-12-30.", "Rules in force that night: x.",
                      "confirmed: " + "vehicle #1b9205 " * 60], "written_late": True}
    with pytest.raises(SystemExit, match="nothing is left here to trim"):
        bf._fit_to_cap(seed, NIGHT, cap=200)


def test_a_correction_lands_beside_the_entry_it_corrects() -> None:
    trigger = bf.build_trigger(bf.LAST_NIGHT, [ROW], [], counted_at=datetime(2026, 12, 31, 14, 0, tzinfo=timezone.utc),
                               corrects=(STORED_AT, {"confirmed": 81, "disconfirmed": 0, "unscored": 9}))
    seed = json.loads(trigger.prompt_seed)
    assert trigger.source_ref == "walkway_grade:walkway:2026-12-29:correction"
    assert trigger.source_kind == "manual"  # a correction is this script's entry too: the marker applies to it
    assert seed["correction"] is True and seed["written_late"] is True
    assert "81 confirmed" in seed["lines"][0] and "Correction of the walkway grade" in trigger.summary


def test_a_failed_compose_is_found_by_the_id_the_consumer_derives(monkeypatch, capsys) -> None:
    """The act carries a derived id, not the envelope's. An open act is waited for, a failed one is not a skip."""
    trigger = bf.build_trigger(NIGHT, [ROW], [], counted_at=COUNTED)
    want = bf.act_emit.compose_correlation_id(bf.cooldown_key_for_trigger(trigger), "corr-1")
    assert bf.act_corr(trigger, "corr-1") == want != "corr-1"
    acts = [{**_act_row(""), "outcome_value": None, "closed_at": None},
            {**_act_row("error=RuntimeError written_late"), "outcome_value": 0}]
    monkeypatch.setattr(bf, "VERIFY_POLL_SEC", 0)
    monkeypatch.setattr(bf, "read", lambda q: [acts.pop(0)] if f"correlation_id = '{want}'" in q else [])
    assert bf.verify_write(NIGHT, trigger.source_ref, corr=want, wait_sec=60) == 1
    out = capsys.readouterr().out
    assert acts == [] and "the compose failed" in out and "MISSING" not in out and "still open" not in out


def test_check_does_not_clear_a_correction_that_never_landed(monkeypatch, capsys) -> None:
    nightly = {"entry_id": "e-old", "created_at": STORED_AT, "source_kind": "scheduler"}
    monkeypatch.setattr(bf, "read", lambda q: [] if ":correction" in q else [nightly] if "journal_entries" in q
                        else [_act_row(ACT_NOTE_BARE)])
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-29", "--check", "--correct"])
    assert bf.main() == 1 and "MISSING" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-29", "--check"])
    assert bf.main() == 0


def test_a_dry_run_sends_nothing(monkeypatch, capsys) -> None:
    async def never(*_a):
        raise AssertionError("sent")
    monkeypatch.setattr(bf, "send", never)
    monkeypatch.setattr(bf, "read", lambda q: [ROW] if "expectation_id" in q else [])
    monkeypatch.setattr(sys, "argv", ["x", "2026-12-21"])
    assert bf.main() == 0 and "nothing was sent" in capsys.readouterr().out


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
    assert bf.main() == 0 and "already has" in capsys.readouterr().out
    entry["body"] = "47 confirmed."   # the quote must stand in the stored text
    assert bf.main() == 0 and "does not say '90 confirmed rows'" in capsys.readouterr().out
