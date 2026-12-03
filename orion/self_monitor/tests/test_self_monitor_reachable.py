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
    # the served model is the bet's belief_key, so a later change of served model is a series break
    assert bet.belief_key == "reachable_activity_logit"


def test_open_hours_are_not_bets_and_state_model_hours_are_masked() -> None:
    assert adapters.reachable(_row(0, 0.42, None, settled_at=None)) is None
    assert adapters.reachable(_row(0, 0.42, None)) is None
    masked = adapters.Masked("juniper.reachable", adapters.REACHABLE_MASKED_WHY)
    # the producer stamps served = reachable_state when the activity model did not run (Orion's review of #4100)
    assert adapters.reachable(_row(0, 0.05, True, served="reachable_state")) == masked
    # rows written before that stamp say reachable_activity_logit with p == p_state
    assert adapters.reachable(_row(0, 0.05, True)) == masked


def test_masked_hours_are_counted_on_the_faculty_and_all_masked_reads_unknown() -> None:
    from orion.self_monitor.collect import erred_sources

    rows = [_row(i, 0.5 if i % 2 else 0.02, bool(i % 2)) for i in range(20)]
    rows += [_row(100 + i, 0.05, False, served="reachable_state") for i in range(5)]
    state = build_state({"prediction_reachable_forecast": rows}, now=NOW, window_days=7.0)
    (rec,) = [f for f in state.faculties if f.faculty == "juniper.reachable"]
    assert rec.n_graded == 20
    assert f"left out 5 of 25 settled rows: {adapters.REACHABLE_MASKED_WHY}" in rec.reasons
    assert not any(e.startswith("prediction_reachable_forecast") for e in state.source_errors)
    # the typing log down all week: every hour masked. The source was read, so no source error: the faculty
    # gets an empty record (unknown) that carries the count, and its held status drops like any faculty with
    # no graded bets (review of this PR: a source error froze the last status for the whole outage).
    dark = [_row(i, 0.05, False, served="reachable_state") for i in range(30)]
    state = build_state({"prediction_reachable_forecast": dark}, now=NOW, window_days=7.0)
    (rec,) = [f for f in state.faculties if f.faculty == "juniper.reachable"]
    assert rec.candidate_status == "unknown" and rec.n_graded == 0
    assert rec.sources == ["prediction_reachable_forecast"]
    assert f"left out 30 of 30 settled rows: {adapters.REACHABLE_MASKED_WHY}" in rec.reasons
    assert "prediction_reachable_forecast" not in erred_sources(state)
    assert not any(e.startswith("prediction_reachable_forecast") for e in state.source_errors)


def test_an_all_masked_week_drops_the_held_status_instead_of_freezing_it() -> None:
    from orion.self_monitor.host import evaluate
    from orion.self_monitor.record import HOLD

    live = [_row(i, 0.5 if i % 2 else 0.02, bool(i % 2)) for i in range(40)]
    ev = evaluate(build_state({"prediction_reachable_forecast": live}, now=NOW, window_days=7.0), None, now=NOW)
    carry = ev.carry
    assert carry["juniper.reachable"]["status"] not in ("unknown", None)
    dark = [_row(i, 0.05, False, served="reachable_state") for i in range(40)]
    for k in range(1, HOLD + 1):
        t = NOW + timedelta(hours=k)
        ev = evaluate(build_state({"prediction_reachable_forecast": dark}, now=t, window_days=7.0), carry, now=t)
        carry = ev.carry
    assert carry["juniper.reachable"]["status"] == "unknown"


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
    assert plain_name("juniper.reachable") == "guesses that a non-Orion chat message arrives within the hour"