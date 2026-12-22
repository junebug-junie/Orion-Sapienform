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

T0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def _row(day: float, outcome, *, unreadable=None, landed=True, reason=None):
    return {"run_id": f"r{day}", "started_at": (T0 + timedelta(days=day)).isoformat(), "outcome": outcome,
            "unreadable": unreadable or {}, "outcome_reason": reason, "landed": landed}


SEVEN = [_row(d, "stored") for d in range(5)] + [_row(5, "reaffirmed"), _row(6, "reaffirmed")]


def test_the_trial_passes_at_14_days_with_seven_whole_answers_of_both_kinds() -> None:
    assert gate.evaluate(SEVEN, now=T0 + timedelta(days=14))["met"] is True
    early = gate.evaluate(SEVEN, now=T0 + timedelta(days=13, hours=23))
    assert early["met"] is False and early["waiting_for"] == ["14 days end 2027-01-06T12:00+00:00"]


@pytest.mark.parametrize("swap", [
    _row(6, "reaffirmed", unreadable={"chat": "TimeoutError"}),
    _row(6, "refused", reason="no_independent_cite", landed=False),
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
        if query == gate.UNMARKED_SQL:
            return "0"
        moved = [{**r, "started_at": (datetime.fromisoformat(r["started_at"]) + shift).isoformat()} for r in rows]
        return json.dumps(moved)

    monkeypatch.setattr(gate, "_read", read)
    assert gate.main([]) == code
    assert ("CANNOT CHECK" in "".join(capsys.readouterr())) is (code == 2)
