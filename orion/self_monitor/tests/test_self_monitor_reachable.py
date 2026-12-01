"""Shared bet primitives Patch C: the reachable forecast is a graded bet on the self-reading."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

from orion.self_monitor import adapters
from orion.self_monitor.collect import SOURCES, build_state
from orion.self_monitor.names import plain_name

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _row(i: int, p: float, happened, **kw) -> dict:
    origin = NOW - timedelta(hours=i + 2)
    row = {"forecast_id": f"reachable:{origin:%Y-%m-%dT%H}", "issued_at": origin + timedelta(minutes=1),
           "settled_at": origin + timedelta(hours=1, minutes=12), "served": "reachable_activity_logit",
           "p": p, "p_state": 0.05, "p_baseline": 0.03, "happened": happened}
    row.update(kw)
    return row


def test_a_settled_hour_is_an_event_bet_at_the_served_p() -> None:
    bet = adapters.reachable(_row(0, 0.42, True))
    assert bet.faculty == "juniper.reachable" and bet.claim_kind == "event"
    assert bet.stated == 0.42 and bet.outcome == "upheld" and bet.settled_by == "world"
    assert bet.made_at < bet.settled_at
    assert adapters.reachable(_row(0, 0.42, False)).outcome == "refuted"
    # a served comparison model states its own column
    assert adapters.reachable(_row(0, 0.42, False, served="reachable_state")).stated == 0.05


def test_open_and_untyped_hours_are_not_bets() -> None:
    assert adapters.reachable(_row(0, 0.42, None, settled_at=None)) is None
    assert adapters.reachable(_row(0, 0.42, None)) is None
    # untyped-hour mask: the typing log did not cover the 6 h before the origin, so the activity model
    # did not run and p is the state model's (reachable.forecast)
    assert adapters.reachable(_row(0, 0.05, True)) is None


def test_collect_reads_the_table_and_the_faculty_reaches_the_state() -> None:
    sql = next(s for name, s, _ in SOURCES if name == "prediction_reachable_forecast")
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE prediction_reachable_forecast (forecast_id text, origin text, issued_at text, "
               "settled_at text, served text, p real, p_state real, p_baseline real, happened int)")
    rows = [_row(i, 0.5 if i % 2 else 0.02, bool(i % 2)) for i in range(40)] + [_row(99, 0.3, None, settled_at=None)]
    db.executemany("INSERT INTO prediction_reachable_forecast VALUES (:forecast_id, :issued_at, :issued_at, "
                   ":settled_at, :served, :p, :p_state, :p_baseline, :happened)",
                   [{**r, "issued_at": r["issued_at"].isoformat(),
                     "settled_at": r["settled_at"].isoformat() if r["settled_at"] else None} for r in rows])
    got = [dict(r) for r in db.execute(sql, {"since": (NOW - timedelta(days=7)).isoformat()})]
    assert len(got) == 40
    for r in got:
        r["happened"] = bool(r["happened"])
    results = {name: [] for name, _, _ in SOURCES}
    results["prediction_reachable_forecast"] = got
    state = build_state(results, now=NOW, window_days=7.0)
    (rec,) = [f for f in state.faculties if f.faculty == "juniper.reachable"]
    assert rec.gradeability == "graded" and rec.n_graded == 40 and rec.claim_kind == "event"
    assert rec.brier is not None and rec.brier_skill > 0
    assert not state.source_errors


def test_the_faculty_has_a_plain_name() -> None:
    assert plain_name("juniper.reachable") == "guesses that Juniper writes to me within the hour"
