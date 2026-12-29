"""The counts of scripts/check_self_now_gate.py (issue #5678). Its SQL is tested against a real Postgres in
services/orion-hub/tests/test_self_now_sitting_pg.py."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_self_now_gate", Path(__file__).resolve().parents[1] / "scripts" / "check_self_now_gate.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

T0 = datetime(2027, 1, 23, 12, 0, tzinfo=timezone.utc)


def _row(day: float, outcome, *, unreadable=None, landed=True, reason=None):
    return {"run_id": f"r{day}", "started_at": (T0 + timedelta(days=day)).isoformat(), "outcome": outcome,
            "unreadable": unreadable or {}, "outcome_reason": reason, "landed": landed, "new_kind": True}


SEVEN = [_row(d, "stored") for d in range(5)] + [_row(5, "reaffirmed"), _row(6, "reaffirmed")]


def test_the_trial_passes_at_14_days_with_seven_whole_answers_of_both_kinds() -> None:
    assert gate.evaluate(SEVEN, now=T0 + timedelta(days=14))["met"] is True
    early = gate.evaluate(SEVEN, now=T0 + timedelta(days=13, hours=23))
    assert early["met"] is False and early["waiting_for"] == ["14 days end 2027-02-06T12:00+00:00"]


@pytest.mark.parametrize("swap", [
    _row(6, "reaffirmed", unreadable={"chat": "TimeoutError"}),
    _row(6, "refused", reason="rests_on_no_record_that_was_shown", landed=False),
    _row(6, None, landed=False),
    _row(6, "stored", landed=False),
])
def test_blind_refused_unfinished_and_unlanded_sittings_do_not_count(swap) -> None:
    got = gate.evaluate(SEVEN[:6] + [swap], now=T0 + timedelta(days=20))
    assert got["whole"] == 6 and got["waiting_for"] == ["1 more whole answers"]


def test_seven_answers_of_one_kind_are_not_enough() -> None:
    changed = gate.evaluate([_row(d, "stored") for d in range(7)], now=T0 + timedelta(days=20))
    same = gate.evaluate([_row(d, "reaffirmed") for d in range(7)], now=T0 + timedelta(days=20))
    assert changed["waiting_for"] == ["an unchanged answer"]
    assert same["waiting_for"] == ["a changed answer"]


def test_no_sitting_means_the_clock_has_not_started() -> None:
    got = gate.evaluate([], now=T0)
    assert got["started_at"] is None and got["met"] is False
    assert "clock has not started" in gate.render(got)


def test_a_missing_source_is_named_and_an_unknown_outcome_is_an_error() -> None:
    rows = [_row(0, "stored", unreadable={"chat": "TimeoutError", "charter": "OSError"}),
            _row(1, "stored", unreadable={"chat": "TimeoutError"})]
    assert "partly blind      2 (chat: 2, charter: 1), not counted" in gate.render(gate.evaluate(rows, now=T0))
    with pytest.raises(ValueError):
        gate.evaluate([_row(0, "published")], now=T0)


@pytest.mark.parametrize("rows, days_ago, code", [(SEVEN, 20, 0), (SEVEN[:3], 20, 1), (None, 0, 2)])
def test_exit_codes(monkeypatch, capsys, rows, days_ago, code) -> None:
    shift = datetime.now(timezone.utc) - timedelta(days=days_ago) - T0

    def read(query: str) -> str:
        if rows is None:
            raise RuntimeError('relation "self_now_sitting" does not exist')
        if query == gate.META_SQL:
            return json.dumps({"unmarked": 0, "last_asked_at": None, "hub_can_write": True})
        moved = [{**r, "started_at": (datetime.fromisoformat(r["started_at"]) + shift).isoformat()} for r in rows]
        return json.dumps(moved)

    monkeypatch.setattr(gate, "_read", read)
    monkeypatch.setattr(gate, "NEW_KIND_SINCE", datetime(2020, 1, 1, tzinfo=timezone.utc))  # the rows end today
    assert gate.main([]) == code
    assert ("CANNOT CHECK" in "".join(capsys.readouterr())) is (code == 2)


def test_a_missing_grant_or_a_sitting_without_a_row_is_a_problem_not_an_all_clear() -> None:
    asked = T0.isoformat()
    got = gate.evaluate([], now=T0, meta={"unmarked": 2, "last_asked_at": asked, "hub_can_write": False})
    text = gate.render(got)
    assert "PROBLEM: Hub may not write self_now_sitting" in text
    assert "has no row" not in text  # asked this minute: the row may still be on its way
    assert "unmarked          2 new versions" in text
    # The ask and the start row carry the same instant, so a recorded sitting is no problem.
    fine = gate.evaluate([_row(0, "stored")], now=T0, meta={"last_asked_at": asked, "hub_can_write": True})
    assert fine["problems"] == [] and fine["notes"] == []

    def later(minutes):
        return gate.evaluate([_row(0, "stored")], now=T0 + timedelta(days=1, minutes=minutes), meta={
            "last_asked_at": (T0 + timedelta(days=1)).isoformat(), "hub_can_write": True})["problems"]

    assert later(5) == []  # the ask is written first; the row may still be on its way
    assert len(later(11)) == 1 and "has no row" in later(11)[0]


def test_an_ask_from_before_the_table_is_a_note_not_a_problem() -> None:
    """Live on 2026-12-22: self.now was asked 16:44Z, hours before the table existed."""
    got = gate.evaluate([], now=gate.NEW_KIND_SINCE + timedelta(days=1), meta={
        "unmarked": 1, "last_asked_at": "2026-12-22T16:44:38.86945+00:00", "hub_can_write": True})
    assert got["problems"] == [] and len(got["notes"]) == 1
    assert "PROBLEM" not in gate.render(got) and "NOTE: self.now was last asked 2026-12-22T16:44" in gate.render(got)


def test_a_trial_that_never_starts_is_a_problem() -> None:
    """From Orion's second review of PR #5759: with no sitting at all, nobody would have been told."""
    old_ask = {"last_asked_at": "2026-12-22T16:44:38.86945+00:00", "hub_can_write": True}
    live = gate.NEW_KIND_SINCE
    assert gate.evaluate([], now=live + timedelta(days=2, hours=23), meta=old_ask)["problems"] == []
    assert gate.evaluate([], now=live + timedelta(days=3, hours=1), meta=old_ask)["problems"] == [
        "no whole answer for 3 days; no sitting has a row yet"]
    # Asked since Hub can record: the row is lost, and that shows after ten minutes, not after three days.
    lost = {**old_ask, "last_asked_at": (live + timedelta(hours=1)).isoformat()}
    assert gate.evaluate([], now=live + timedelta(hours=1, minutes=9), meta=lost)["problems"] == []
    assert gate.evaluate([], now=live + timedelta(hours=1, minutes=11), meta=lost)["problems"] == [
        f"the newest sitting, asked {lost['last_asked_at']}, has no row"]


def test_a_changed_answer_whose_earlier_version_is_gone_is_a_problem_and_does_not_count() -> None:
    gone = {**_row(1, "stored"), "prior_missing": True, "version": 151, "retest_outcome": "moved"}
    got = gate.evaluate([_row(0, "stored"), gone], now=T0 + timedelta(days=1))
    assert len(got["problems"]) == 1 and "v151 (moved)" in got["problems"][0] and "has no row" in got["problems"][0]
    assert (got["changed"], got["whole"], got["stored_with_prior_missing"]) == (1, 1, ["v151 (moved)"])
    # A repeat points at the old version; what that one pointed at is not this sitting's doing.
    assert gate.evaluate([{**gone, "outcome": "reaffirmed"}], now=T0 + timedelta(days=1))["problems"] == []


def test_a_stalled_trial_says_so_and_why() -> None:
    rows = [_row(0, "stored"), _row(1, "stored", unreadable={"body": "TimeoutError"}),
            _row(2, "refused", reason="rests_on_no_record_that_was_shown"), _row(3, None)]
    assert gate.evaluate(rows, now=T0 + timedelta(days=3))["problems"] == []
    assert gate.evaluate(rows, now=T0 + timedelta(days=4, hours=1))["problems"] == [
        "no whole answer for 4 days; the last sittings: partly blind (body), refused (rests_on_no_record_that_was_shown), "
        "still running"]
    # No whole answer ever: the wait is counted from the first sitting.
    assert len(gate.evaluate(rows[1:], now=T0 + timedelta(days=5))["problems"]) == 1
    # All answers are in and only the 14 days are left: no answer is missing, so nothing is stalled.
    assert gate.evaluate(SEVEN, now=T0 + timedelta(days=10))["problems"] == []
    assert gate.evaluate(SEVEN, now=T0 + timedelta(days=30))["problems"] == []
    one_kind = [_row(d, "stored") for d in range(7)]
    assert len(gate.evaluate(one_kind, now=T0 + timedelta(days=10))["problems"]) == 1


def test_a_stall_names_the_skips_that_left_no_sitting() -> None:
    """A skip leaves no row, so the last endings alone would explain a stall with older sittings."""
    skip = {"at": (T0 + timedelta(days=4)).isoformat(), "reason": "self_now_not_held: chats", "count": 9}
    stalled = gate.evaluate([_row(0, "stored")], now=T0 + timedelta(days=5), meta={"last_skip": skip})
    assert len(stalled["problems"]) == 1 and stalled["notes"] == []
    assert "the last sittings: stored; self.now was picked at" in stalled["problems"][0]
    assert "self_now_not_held: chats (9 skips ever)" in stalled["problems"][0]
    # Not stalled yet: a note. Older than the newest sitting: it has started since, so nothing.
    assert len(gate.evaluate([_row(3, "stored")], now=T0 + timedelta(days=5), meta={"last_skip": skip})["notes"]) == 1
    assert gate.evaluate([_row(4.5, "stored")], now=T0 + timedelta(days=5), meta={"last_skip": skip})["notes"] == []
    assert len(gate.evaluate([], now=gate.NEW_KIND_SINCE, meta={"last_skip": skip})["notes"]) == 1


def test_past_day_14_it_says_the_trial_keeps_running() -> None:
    late = gate.evaluate(SEVEN[:5], now=T0 + timedelta(days=14))
    assert late["met"] is False and "does not fail or reset" in late["notes"][0]
    assert gate.evaluate(SEVEN[:5], now=T0 + timedelta(days=13))["notes"] == []
    assert gate.evaluate(SEVEN, now=T0 + timedelta(days=15))["notes"] == []


def test_only_sittings_of_the_new_kind_count_and_the_clock_starts_with_them() -> None:
    old = {**_row(-3, "stored"), "new_kind": False}
    early = {**_row(0, "stored"), "started_at": (gate.NEW_KIND_SINCE - timedelta(seconds=1)).isoformat()}
    got = gate.evaluate([early, old, _row(0, "stored")], now=T0 + timedelta(days=1))
    assert (got["whole"], got["old_kind"], got["started_at"]) == (1, 2, T0.isoformat())
    assert gate.HUB_RECORDS_SINCE == datetime(2026, 12, 23, 3, 19, 20, tzinfo=timezone.utc)  # the old constant stands


def _draft(day: float, reason=None):
    return {**_row(day, None, landed=False), "draft_state": "waiting", "reread_last_reason": reason, "reread_tries": 4,
            "finished_at": (T0 + timedelta(days=day)).isoformat()}


def test_a_draft_waits_in_the_open_and_after_three_days_it_is_a_problem_with_its_reason() -> None:
    fresh = gate.evaluate([_draft(0)], now=T0 + timedelta(days=1, hours=1))
    assert fresh["whole"] == 0 and fresh["problems"] == [] and fresh["never_finished"] == fresh["running"] == 0
    assert "NOTE: waiting for Orion, 1 day:" in gate.render(fresh)
    late = gate.evaluate([_draft(0, "host_resting")], now=T0 + timedelta(days=5))
    assert late["problem_kinds"] == ["draft_waits"] and "waiting for Orion, 5 days" in late["problems"][0]
    assert "Orion has not said no" in late["problems"][0] and "turn 4 times" in late["problems"][0] and "host_resting" in late["problems"][0]


def test_an_answer_orion_took_back_does_not_count() -> None:
    got = gate.evaluate(SEVEN[:6] + [{**_row(6, "reaffirmed"), "withdrawn": True}], now=T0 + timedelta(days=20))
    assert (got["whole"], got["withdrawn"], got["met"]) == (6, 1, False)


def test_meeting_the_counts_is_not_the_whole_trial() -> None:
    assert "also needs Juniper and Orion" in gate.render(gate.evaluate(SEVEN, now=T0 + timedelta(days=14)))


def test_a_changed_answer_with_the_same_stored_words_is_a_problem() -> None:
    """From Orion's third review: a broken comparison would otherwise look like Orion rewriting every day."""
    same = {**_row(1, "stored"), "same_text": True, "version": 151, "retest_outcome": "moved"}
    got = gate.evaluate([_row(0, "stored"), same], now=T0 + timedelta(days=1))
    assert len(got["problems"]) == 1 and "v151 (moved)" in got["problems"][0]
    assert "PROBLEM: stored as changed, but the words are the same" in gate.render(got)
    assert (got["changed"], got["whole"]) == (1, 1)
    # It cannot be the changed answer that passes the trial.
    repeats = [_row(d, "reaffirmed") for d in range(2, 9)]
    late = gate.evaluate([same, *repeats], now=T0 + timedelta(days=20))
    assert late["met"] is False and late["waiting_for"] == ["a changed answer"]
    # A partly blind one is named here and nowhere else.
    blind = gate.evaluate([{**same, "unreadable": {"chat": "TimeoutError"}}], now=T0 + timedelta(days=1))
    assert (len(blind["problems"]), blind["partly_blind"], blind["changed"]) == (1, 0, 0)
    # A repeat points at the old version, which may itself equal the one before it: not this sitting's doing.
    assert gate.evaluate([{**same, "outcome": "reaffirmed"}], now=T0 + timedelta(days=1))["problems"] == []


def test_an_open_sitting_is_running_for_two_days_and_then_never_finished() -> None:
    def got(hours):
        r = gate.evaluate([_row(0, None)], now=T0 + timedelta(hours=hours))
        return r["running"], r["never_finished"]

    assert (got(26), got(49)) == ((1, 0), (0, 1))  # one real run took 25 h


def test_a_charter_that_changed_between_sittings_is_counted() -> None:
    rows = [{**_row(d, "stored"), "charter_sha256": sha} for d, sha in enumerate(["aa", "bb", "bb", None])]
    assert gate.evaluate(rows, now=T0)["charter_texts"] == 2


def test_with_a_dsn_it_reads_over_tcp_and_only_as_orion_readonly(monkeypatch) -> None:
    """Orion's turn container may not docker exec (Orion's review of PR #5695, question 7)."""
    import orion.db_readonly as db

    class _Cur:
        def __init__(self, role): self.role, self.sql = role, ""
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def execute(self, sql): self.sql = sql
        def fetchone(self): return (self.role if self.sql == "SELECT current_user" else "[]",)

    class _Conn:
        def __init__(self, role): self.role = role
        def cursor(self): return _Cur(self.role)
        def close(self): pass

    monkeypatch.setattr(gate.subprocess, "run", lambda *_a, **_k: pytest.fail("used docker"))
    monkeypatch.delenv("ORION_READONLY_PG_DSN", raising=False)
    monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "postgresql://x")
    monkeypatch.setattr(db, "open_readonly_connection", lambda *_a, **_k: _Conn("orion_readonly"))
    assert gate._read("SELECT 1") == "[]"
    monkeypatch.setattr(db, "open_readonly_connection", lambda *_a, **_k: _Conn("postgres"))
    with pytest.raises(RuntimeError, match="only orion_readonly"):
        gate._read("SELECT 1")
    monkeypatch.setattr(db, "open_readonly_connection", lambda *_a, **_k: None)
    with pytest.raises(RuntimeError):
        gate._read("SELECT 1")
